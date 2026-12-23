"""Tests for the shared BEV scoring: road height, late images, same-image detections and camera coverage."""

import json

import numpy as np
import pyarrow as pa
import pyarrow.feather as ft

from .av2 import AV2_GROUND_Z
from .av2_score import RING
from .bev import Detection3D
from .rig import View
from .scoring import bridge_overlay, evaluate_bridge, fuse_views, iter_tracks, match_labels
from .test_surround import fixture

YAW = {'FRONT': 0, 'FRONT_LEFT': 45, 'FRONT_RIGHT': -45, 'LEFT': 100, 'RIGHT': -100, 'REAR_LEFT': 153, 'REAR_RIGHT': -153}
STILL = np.eye(3), np.zeros(3)


def person(role, x, y, confidence):
  return Detection3D(role, 'person', 'person', confidence, x, y, float(np.hypot(x, y)), (0, 0, 1, 1))


def packet(camera, points, ns):
  """Boxes whose bottom edge touches the road at the given points."""
  u, v, ok = camera.project(np.array([[x, y, AV2_GROUND_Z] for x, y in points], dtype=float).reshape(-1, 3))
  assert ok.all()
  boxes = [[float(a) - 1, float(b) - 5, float(a) + 1, float(b)] for a, b in zip(u, v, strict=True)]
  return {'ns': ns, 'detections': [{'label': 'car', 'confidence': 0.9, 'box': b} for b in boxes]}


def test_objects_stand_on_the_road_below_the_av2_origin():
  cam = fixture(View.FRONT)
  frames = [{'ref_ns': 0, 'cameras': {'FRONT': packet(cam, [(20.0, 1.0)], 0)}}]
  _, fused, _, _ = next(iter_tracks({View.FRONT: cam}, {0: STILL}, frames, {View.FRONT}, None))
  np.testing.assert_allclose([fused[0].x, fused[0].y], [20.0, 1.0], atol=1e-3)


def test_images_after_the_decision_are_dropped():
  cams = {View.FRONT: fixture(View.FRONT), View.LEFT: fixture(View.LEFT, 90.0)}
  frames = [{'ref_ns': 100, 'cameras': {'FRONT': packet(cams[View.FRONT], [(10.0, 0.0)], 100), 'LEFT': packet(cams[View.LEFT], [(0.0, 9.0)], 101)}}]
  poses = {100: STILL}
  seen = [{r for o in fused for r in o.roles} for anchor in (100, None) for _, fused, _, _ in iter_tracks(cams, poses, frames, set(cams), anchor)]
  assert seen == [{View.FRONT}, {View.FRONT, View.LEFT}]


def test_ego_speed_and_track_velocity():
  cam = fixture(View.FRONT)
  poses = {i * 100_000_000: (np.eye(3), np.array([float(i), 0.0, 0.0])) for i in range(4)}
  # A parked car 20 m ahead of the first position.
  frames = [{'ref_ns': ts, 'cameras': {'FRONT': packet(cam, [(20.0 - p[1][0], 0.0)], ts)}} for ts, p in poses.items()]
  *_, (_, _, tracks, speed) = iter_tracks({View.FRONT: cam}, poses, frames, {View.FRONT}, None)
  assert abs(speed - 10.0) < 1e-9
  assert len(tracks) == 1 and tracks[0].hits == 4 and abs(tracks[0].vx) < 1e-3


def test_same_image_detections_stay_apart():
  pair = [person(View.FRONT, 8.0, 0.0, 0.9), person(View.FRONT, 8.0, 1.2, 0.8)]
  assert len(fuse_views(pair)) == 2
  # A second camera joins the nearer of the two.
  merged = fuse_views([*pair, person(View.FRONT_LEFT, 8.0, 1.0, 0.8)])
  assert [(o.votes, o.roles) for o in merged] == [(1, (View.FRONT,)), (2, (View.FRONT, View.FRONT_LEFT))]
  assert abs(merged[1].y - 1.1) < 1e-9 and merged[1].confidence == 0.8


def test_labels_match_within_class():
  world_r = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
  world_t = np.array([5.0, 5.0, 0.0])

  def place(x, y):
    return (world_r @ [x, y, 0.0] + world_t)[None]

  actors = {'walker': ('person', place(8.0, 0.5)), 'car': ('vehicle', place(8.0, 0.0)), 'far': ('person', place(20.0, 0.0))}
  pairs = match_labels(actors, (world_r, world_t), fuse_views([person(View.FRONT, 8.0, 0.0, 0.9)]))
  assert [u for u, _ in pairs] == ['walker'] and abs(pairs[0][1] - 0.5) < 1e-9
  assert match_labels(actors, (world_r, world_t), []) == [] == match_labels({}, (world_r, world_t), [])


def test_bridge_ignores_sweeps_without_every_camera(tmp_path):
  cams = {View[name]: fixture(View[name], yaw) for name, yaw in YAW.items()}
  assert set(cams) == RING
  specs = [
    {'role': c.view.name, 'width': c.width, 'height': c.height, 'K': c.K.tolist(),
     'vehicle_from_camera': c.vehicle_from_camera.tolist(), 'center': c.center.tolist()}
    for c in cams.values()
  ]
  (tmp_path / 'rig.json').write_text(json.dumps({'coordinate_system': 'forward-left-up', 'time_unit': 'ns', 'cameras': specs}))
  # The clip covers the first two of four label sweeps. In the second, one rear image is 40 ms away.
  stamps = [0, 100_000_000, 200_000_000, 300_000_000]
  images = [{r.name: packet(c, [(10.0, 0.0)] if r == View.FRONT else [], ts) for r, c in cams.items()} for ts in stamps[:2]]
  images[1]['REAR_LEFT']['ns'] += 40_000_000
  (tmp_path / 'boxes.json').write_text(json.dumps({'frames': images}))
  pose = {'qx': 0.0, 'qy': 0.0, 'qz': 0.0, 'qw': 1.0, 'tx_m': 0.0, 'ty_m': 0.0, 'tz_m': 0.0}
  label = {**pose, 'tx_m': 10.0, 'category': 'REGULAR_VEHICLE', 'num_interior_pts': 50, 'length_m': 4.0, 'width_m': 2.0, 'height_m': 1.5, 'track_uuid': 'a'}
  for name, row in (('city_SE3_egovehicle', pose), ('annotations', label)):
    ft.write_feather(pa.Table.from_pylist([{**row, 'timestamp_ns': ts} for ts in stamps]), tmp_path / f'{name}.feather')

  layouts = evaluate_bridge(tmp_path, tmp_path / 'rig.json', tmp_path / 'boxes.json')['layouts']
  for row in layouts.values():
    assert (row['sweeps'], row['gt_observations'], row['matched_observations'], row['recall']) == (1, 1, 1, 1.0)
    assert row['median_loc_error_m'] == 0.0

  # The same car, 10 m ahead, is confirmed in the second camera frame.
  first, second = bridge_overlay(tmp_path, tmp_path / 'rig.json', tmp_path / 'boxes.json')['frames']
  assert first == {'tracks': [], 'alerts': []}
  assert [(t['tag'], t['x'], t['y'], t['n'], t['nf'], t['alerts']) for t in second['tracks']] == [('vehicle', 10.0, 0.0, 1, False, ['front_conflict'])]
