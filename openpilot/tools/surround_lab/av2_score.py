"""Study camera coverage on labeled AV2 camera replay. Never publishes model or vehicle messages."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pyarrow.feather as ft
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation

from .rig import View, load_rig, require
from .detector import GROUPS

TAGS = {'REGULAR_VEHICLE': 'vehicle', 'TRUCK': 'vehicle', 'PEDESTRIAN': 'person'}
FRONT = {View.FRONT, View.FRONT_LEFT, View.FRONT_RIGHT}
REAR = {View.REAR_RIGHT, View.REAR_LEFT}
RING = FRONT | REAR | {View.LEFT, View.RIGHT}
LAYOUTS = {'center': {View.FRONT}, 'forward_three': FRONT, 'forward_plus_rear': FRONT | REAR, 'all_seven': RING}
CORNERS = np.asarray(list(itertools.product([-0.5, 0.5], repeat=3)))


def rotation(row):
  return Rotation.from_quat([row[k] for k in ('qx', 'qy', 'qz', 'qw')]).as_matrix()


def vec(row):
  return np.asarray([row[k] for k in ('tx_m', 'ty_m', 'tz_m')])


def project_box(camera, box):
  """Filter small and truncated cuboids. A valid projection can still be occluded."""
  require(camera.lens == 'pinhole', 'AV2 projection requires rectified images')
  raw = (box - camera.center) @ camera.vehicle_from_camera
  if raw[:, 2].min() <= 0.01:
    return None
  pixels = raw @ camera.K.T
  xy = pixels[:, :2] / pixels[:, 2:]
  lo, hi = xy.min(axis=0), xy.max(axis=0)
  limits = np.array([camera.width, camera.height])
  if np.any(xy[-1] < 0) or np.any(xy[-1] >= limits):
    return None
  left = np.maximum(lo, 0)
  right = np.minimum(hi, limits)
  if np.any(right - left < [8.0, 20.0]) or np.prod(right - left) < 0.5 * np.prod(hi - lo):
    return None
  return np.r_[left, right]


def match(boxes, observations, threshold):
  """Maximize valid one-to-one matches, breaking ties by summed IoU."""
  require(0 < threshold <= 1, 'bad IoU')
  if not boxes or not observations:
    return {}
  ids = list(boxes)
  a = np.array([boxes[i] for i in ids])
  b = np.asarray(observations)
  lo = np.maximum(a[:, None, :2], b[:, :2])
  hi = np.minimum(a[:, None, 2:], b[:, 2:])
  overlap = np.maximum(0, hi - lo).prod(axis=-1)
  area_a = np.prod(a[:, 2:] - a[:, :2], axis=1)
  area_b = np.prod(b[:, 2:] - b[:, :2], axis=1)
  iou = overlap / (area_a[:, None] + area_b[None, :] - overlap)
  weights = np.where(iou >= threshold, min(len(a), len(b)) + 1 + iou, 0.0)
  x, y = linear_sum_assignment(weights, maximize=True)
  return {ids[i]: (int(j), float(iou[i, j])) for i, j in zip(x, y, strict=True) if weights[i, j] > 0}


def sweeps(folder):
  grouped = {}
  poses = {}
  for row in ft.read_table(folder / 'city_SE3_egovehicle.feather').to_pylist():
    poses[row['timestamp_ns']] = rotation(row), vec(row)
  for row in ft.read_table(folder / 'annotations.feather').to_pylist():
    ts = row['timestamp_ns']
    grouped.setdefault(ts, {})
    label = TAGS.get(row['category'])
    center = vec(row)
    if label is None or row['num_interior_pts'] < 5 or not 3 <= np.linalg.norm(center[:2]) <= 35:
      continue
    dims = [row[k] for k in ('length_m', 'width_m', 'height_m')]
    world_r, world_t = poses[ts]
    ego = (CORNERS * dims) @ rotation(row).T + center
    vertices = np.vstack((ego, center)) @ world_r.T + world_t
    grouped[ts][row['track_uuid']] = (label, vertices)
  return poses, grouped


def experiment(folder, manifest, payload):
  cameras = load_rig(manifest)
  require(set(cameras) == RING, 'expected all seven ring cameras')
  frames = payload['frames']
  poses, ref = sweeps(folder)
  clocks = {k: np.asarray([f[k.name]['ns'] for f in frames]) for k in cameras}
  require(all(np.all(np.diff(seq) > 0) for seq in clocks.values()), 'clock regression')
  recent = dict.fromkeys(cameras, -1)
  data = []
  n = 0
  used = 0
  max_delta = 0
  track_ids = {}
  for ts, actors in sorted(ref.items()):
    frames_at = {v: int(np.argmin(abs(seq - ts))) for v, seq in clocks.items()}
    span = max(abs(int(clocks[v][ix]) - ts) for v, ix in frames_at.items())
    if span > 26_000_000:
      continue
    require(all(j > recent[k] for k, j in frames_at.items()), 'frame reused')
    recent = frames_at
    max_delta = max(span, max_delta)
    n += 1
    sequence = {}
    for role, j in frames_at.items():
      cam = cameras[role]
      observed = frames[j][role.name]
      r, t = poses[observed['ns']]
      for tag in ('person', 'vehicle'):
        boxes = {}
        for uid, (kind, vertices) in actors.items():
          if kind != tag:
            continue
          projected = project_box(cam, (vertices - t) @ r)
          if projected is not None:
            boxes[uid] = projected
        hits = [d['box'] for d in observed['detections'] if GROUPS.get(d['label']) == tag]
        pairing = match(boxes, hits, 0.3)
        stricter = match(boxes, hits, 0.5)
        for uid in boxes:
          index = track_ids.setdefault(uid, len(track_ids) + 1)
          key = sequence.setdefault(uid, {'frame': frames_at[View.FRONT], 'id': index, 'tag': tag, 'projected': [], 'matched': [], 'strict': []})
          key['projected'].append(role.name)
          if uid in pairing:
            key['matched'].append(role.name)
          if uid in stricter:
            key['strict'].append(role.name)
    data.extend(sequence.values())
    used += len(actors)
  require(n > 0 and data, 'no aligned annotations')
  return {
    'sweeps': n,
    'max_sweep_offset_ms': max_delta / 1e6,
    'eligible_before_projection': used,
    'tracks': len(track_ids),
    'items': data,
    'summary': {tag: summary([x for x in data if tag == 'all' or x['tag'] == tag]) for tag in ('all', 'person', 'vehicle')},
  }


def summary(data):
  result = {'n': len(data), 'layouts': {}}
  for name, roles in LAYOUTS.items():
    names = {v.name for v in roles}
    result['layouts'][name] = {key: sum(bool(names.intersection(i[key])) for i in data) for key in ['projected', 'matched', 'strict']}
    result['layouts'][name]['distinct_matched_tracks'] = len({i['id'] for i in data if names.intersection(i['matched'])})
  result['extra_by_camera'] = {r.name: sum(i['matched'] == [r.name] for i in data) for r in sorted(RING)}
  return result


if __name__ == '__main__':
  p = argparse.ArgumentParser(description=__doc__)
  for arg in ('folder', 'rig', 'detections', 'out'):
    p.add_argument(arg, type=Path)
  a = p.parse_args()
  result = experiment(a.folder, a.rig, json.loads(a.detections.read_text()))
  a.out.write_text(json.dumps(result, allow_nan=False, separators=(',', ':')) + '\n')
  print(json.dumps(result['summary'], indent=2))
