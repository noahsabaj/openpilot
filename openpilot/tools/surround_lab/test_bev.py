"""Tests for passive BEV lifting, fusion, tracking, and sidecar alerts."""

from dataclasses import replace

import numpy as np
import pytest

from .bev import BevTracker, Detection3D, evaluate_sidecar, fuse_detections, lift_frame, unproject_ground
from .rig import View
from .test_surround import fixture


def test_unproject_ground_round_trip_and_lenses():
  for role, yaw, pts in [
    (View.FRONT, 0.0, np.array([[6.0, 0.0, 0.0], [10.0, 2.5, 0.0], [8.0, -3.0, 0.0]])),
    (View.REAR, 180.0, np.array([[-6.0, 0.0, 0.0], [-10.0, 2.0, 0.0]])),
    (View.BUMPER, 0.0, np.array([[4.0, 0.0, 0.0], [7.0, -1.5, 0.0]])),
  ]:
    cam = fixture(role, yaw)
    xs, ys, ok = cam.project(pts)
    assert ok.all()
    for p, u, v in zip(pts, xs, ys, strict=True):
      hit = unproject_ground(cam, float(u), float(v))
      assert hit is not None
      np.testing.assert_allclose(hit[:2], p[:2], atol=1e-2)

  # Distorted fisheye and brown round-trips.
  base = fixture(View.BUMPER, 0.0)
  for lens, coeffs in [('fisheye', (0.05, -0.01, 0.0, 0.0)), ('brown', (-0.08, 0.02, 0.0, 0.0, 0.0))]:
    cam = replace(base, lens=lens, coeffs=coeffs)
    pt = np.array([[6.0, 1.5, 0.0]])
    u, v, ok = cam.project(pt)
    assert ok.all()
    hit = unproject_ground(cam, float(u[0]), float(v[0]))
    assert hit is not None
    np.testing.assert_allclose(hit[:2], pt[0, :2], atol=5e-2)

  # Above horizon / NaN rejected cleanly.
  assert unproject_ground(base, 32.0, 2.0) is None
  assert unproject_ground(base, float('nan'), 30.0) is None


def test_lift_and_cross_camera_fusion():
  cams = {View.FRONT: fixture(View.FRONT, 0.0), View.FRONT_LEFT: fixture(View.FRONT_LEFT, 35.0)}
  pt = np.array([[10.0, 3.0, 0.0]])
  pkts = {}
  for role, cam in cams.items():
    u, v, ok = cam.project(pt)
    assert ok.all()
    pkts[role.name] = {
      'detections': [
        {'label': 'car', 'confidence': 0.8 if role == View.FRONT else 0.6, 'box': [float(u[0]) - 2, float(v[0]) - 5, float(u[0]) + 2, float(v[0])]}
      ]
    }

  raw = lift_frame(cams, pkts)
  assert len(raw) == 2
  fused = fuse_detections(raw)
  assert len(fused) == 1
  assert fused[0].votes == 2
  assert set(fused[0].roles) == {View.FRONT, View.FRONT_LEFT}
  np.testing.assert_allclose([fused[0].x, fused[0].y], pt[0, :2], atol=0.1)

  # Separate class tags never merge.
  person = Detection3D(View.FRONT, 'person', 'person', 0.9, 10.0, 3.0, 10.4, (0, 0, 1, 1))
  assert len(fuse_detections([*raw, person])) == 2


def test_tracker_ego_motion_and_sidecar_alerts():
  tracker = BevTracker(min_hits=2, max_misses=2)
  # Ego drives forward along +x at 10 m/s; rear car approaches faster at 14 m/s (closing +4 m/s in ego).
  # Also a left blind-spot car rides next to ego at ego (-2.0, +3.2).
  for k in range(5):
    t = 1_000_000_000 + k * 100_000_000
    ego_x = k * 1.0
    pose = (np.eye(3), np.array([ego_x, 0.0, 0.0]))
    rear_ego_x = -14.0 + k * 0.4
    obs = fuse_detections(
      [
        Detection3D(View.REAR, 'vehicle', 'car', 0.9, rear_ego_x, 0.0, abs(rear_ego_x), (0, 0, 1, 1)),
        Detection3D(View.LEFT, 'vehicle', 'car', 0.85, -2.0, 3.2, 3.77, (0, 0, 1, 1)),
        Detection3D(View.FRONT, 'vehicle', 'car', 0.95, 12.0, 0.2, 12.0, (0, 0, 1, 1)),
      ]
    )
    tracks = tracker.step(t, obs, ego_pose=pose)

  assert len(tracks) == 3 and all(tr.confirmed for tr in tracks)
  alerts = evaluate_sidecar(tracks, plan_xy=[[5.0, 0.0], [10.0, 0.0], [15.0, 0.0]], ego_vx_mps=10.0)
  kinds = {a['kind'] for a in alerts}
  assert {'front_conflict', 'blind_spot_left', 'rear_approach'} <= kinds
  by_kind = {a['kind']: a for a in alerts}
  assert by_kind['blind_spot_left']['non_forward_only'] is True
  assert by_kind['rear_approach']['non_forward_only'] is True
  assert by_kind['rear_approach']['closing_vx_mps'] > 2.0
  assert by_kind['front_conflict']['non_forward_only'] is False

  # Same ground speed behind ego produces no false rear_approach alert.
  no_closing = evaluate_sidecar(tracks, ego_vx_mps=15.0)
  assert 'rear_approach' not in {a['kind'] for a in no_closing}

  # Missing detections drop stale tracks after max_misses.
  for k in range(5, 9):
    tracks = tracker.step(1_000_000_000 + k * 100_000_000, [], ego_pose=(np.eye(3), np.array([k * 1.0, 0.0, 0.0])))
  assert tracks == []

  # Timestamp regression and bad plan rejected.
  with pytest.raises(ValueError, match='increase'):
    tracker.step(1_000_000_000, [])
  with pytest.raises(ValueError, match='plan_xy'):
    evaluate_sidecar([], plan_xy=[[1.0, float('nan')]])
