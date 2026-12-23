"""BEV tracking and label matching shared by the AV2 camera studies, and the bridge clip evaluation.

This replaces the matching evaluation in bev.py, which is locked by checksum and kept as the historical version.
"""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from .av2 import AV2_GROUND_Z
from .av2_score import LAYOUTS, sweeps
from .bev import DEFAULT_FUSE_RADIUS, DEFAULT_MATCH_RADIUS, FORWARD_ROLES, BevTracker, FusedObject, _match_points, evaluate_sidecar, lift_frame
from .rig import load_rig, require

STRAIGHT_PATH = ((5.0, 0.0), (10.0, 0.0), (15.0, 0.0), (20.0, 0.0), (25.0, 0.0))


def available(frame, anchor):
  """A nominally synchronized bundle can contain views acquired after the decision."""
  return {k: v for k, v in frame.items() if int(v['ns']) <= anchor}


def fuse_views(detections):
  """Merge detections of one object across cameras. Two detections in the same image always stay apart."""
  clusters = []
  for det in sorted(detections, key=lambda d: (-d.confidence, int(d.role))):
    near = []
    for members in clusters:
      if members[0].tag != det.tag or any(m.role == det.role for m in members):
        continue
      x, y = _center(members)
      near.append((float(np.hypot(det.x - x, det.y - y)), members))
    dist, best = min(near, key=lambda n: n[0], default=(np.inf, None))
    if dist <= DEFAULT_FUSE_RADIUS[det.tag]:
      best.append(det)
    else:
      clusters.append([det])
  return [FusedObject(c[0].tag, *_center(c), c[0].confidence, tuple(sorted(m.role for m in c)), len(c)) for c in clusters]


def _center(members):
  weights = [m.confidence for m in members]
  return tuple(float(np.average([getattr(m, axis) for m in members], weights=weights)) for axis in 'xy')


def iter_tracks(cameras, poses, frames, roles, anchor_ns):
  """Lift, fuse and track each frame, and yield (frame, fused, tracks, ego_vx).

  Images taken after anchor_ns, the decision time, are dropped. Pass None for a clip without one.
  """
  # lift_frame intersects z = 0, so raise the cameras by the depth of the road below the AV2 origin.
  rig = {k: replace(cam, center=cam.center - np.array([0.0, 0.0, AV2_GROUND_Z])) for k, cam in cameras.items() if k in roles}
  ticks = np.asarray(list(poses))
  tracker = BevTracker(min_hits=2, max_misses=3)
  prev = None
  for frame in frames:
    ts = int(frame['ref_ns'])
    packet = frame['cameras'] if anchor_ns is None else available(frame['cameras'], anchor_ns)
    fused = fuse_views(lift_frame(rig, packet, min_score=0.35))
    world_r, world_t = poses[int(ticks[np.argmin(np.abs(ticks - ts))])]
    ego_vx = 0.0
    if prev is not None and ts - prev[0] > 1_000_000:
      ego_vx = float((world_r.T @ (world_t - prev[1]))[0] / ((ts - prev[0]) * 1e-9))
    prev = ts, world_t
    yield frame, fused, tracker.step(ts, fused, ego_pose=(world_r, world_t)), ego_vx


def match_labels(actors, pose, fused):
  """Pair labeled actors with fused objects of the same class. Returns (track_uuid, distance_m) for each match."""
  world_r, world_t = pose
  pairs = []
  for tag, radius in DEFAULT_MATCH_RADIUS.items():
    ids = [u for u, (label, _) in actors.items() if label == tag]
    truth = np.asarray([(world_r.T @ (actors[u][1][-1] - world_t))[:2] for u in ids])
    found = np.asarray([[o.x, o.y] for o in fused if o.tag == tag])
    pairs += [(ids[i], dist) for i, _, dist in _match_points(truth, found, radius)]
  return pairs


NOTE = ' '.join([
  'Flat-ground bottom-center projection vs cuboid center on one AV2 bridge clip. Advisory only; no vehicle control.',
  'Corrected method: only label sweeps where all seven cameras have an image within 26 ms are scored, the road is 0.34 m below',
  'the AV2 origin, and detections from the same image are never merged. The superseded report also counted 272 labels in 48 sweeps',
  'without full camera data as missed. Its recall was 0.1616 / 0.1878 / 0.2390 / 0.2680 for center / forward_three /',
  'forward_plus_rear / all_seven. The sweep correction alone gives 0.2566 / 0.2942 / 0.3761 / 0.4226.',
])


def evaluate_bridge(folder, rig_path, boxes_path):
  """Score BEV fusion and tracking on the label sweeps that the camera clip covers."""
  cameras = load_rig(rig_path)
  images = json.loads(Path(boxes_path).read_text())['frames']
  poses, labels = sweeps(Path(folder))
  clocks = {role.name: np.asarray([f[role.name]['ns'] for f in images]) for role in cameras}
  frames = []
  for ts in sorted(labels):
    nearest = {name: int(np.argmin(np.abs(clock - ts))) for name, clock in clocks.items()}
    if all(abs(int(clocks[name][i]) - ts) <= 26_000_000 for name, i in nearest.items()):
      frames.append({'ref_ns': ts, 'cameras': {name: images[i][name] for name, i in nearest.items()}})
  require(len(frames) > 0, 'no label sweep has all cameras')

  layouts = {}
  for layout, roles in LAYOUTS.items():
    raw = fused_total = truth = 0
    pairs = []
    alerts = []
    for frame, fused, tracks, ego_vx in iter_tracks(cameras, poses, frames, roles, None):
      ts = frame['ref_ns']
      raw += sum(o.votes for o in fused)
      fused_total += len(fused)
      truth += len(labels[ts])
      pairs += match_labels(labels[ts], poses[ts], fused)
      alerts += evaluate_sidecar(tracks, plan_xy=STRAIGHT_PATH, ego_vx_mps=ego_vx)
    errors = [dist for _, dist in pairs]
    kinds = [a['kind'] for a in alerts]
    layouts[layout] = {
      'sweeps': len(frames),
      'raw_ground_hits': raw,
      'fused_objects': fused_total,
      'dedup_removed': raw - fused_total,
      'gt_observations': truth,
      'matched_observations': len(pairs),
      'recall': round(len(pairs) / max(truth, 1), 4),
      'gt_tracks': len({u for f in frames for u in labels[f['ref_ns']]}),
      'matched_tracks': len({u for u, _ in pairs}),
      'median_loc_error_m': round(float(np.median(errors)), 3) if errors else None,
      'p90_loc_error_m': round(float(np.quantile(errors, 0.9)), 3) if errors else None,
      'sidecar_alerts_total': len(alerts),
      'sidecar_alerts_by_kind': {k: kinds.count(k) for k in dict.fromkeys(kinds)},
      'sidecar_non_forward_only': sum(a['non_forward_only'] for a in alerts),
    }
  return {'layouts': layouts, 'note': NOTE}


def bridge_overlay(folder, rig_path, boxes_path):
  """Confirmed tracks and advisory alerts per camera frame, for the Ground view of the site."""
  cameras = load_rig(rig_path)
  images = json.loads(Path(boxes_path).read_text())['frames']
  poses, _ = sweeps(Path(folder))
  frames = []
  for _, _, tracks, ego_vx in iter_tracks(cameras, poses, [{'ref_ns': int(f['FRONT']['ns']), 'cameras': f} for f in images], tuple(cameras), None):
    alerts = evaluate_sidecar(tracks, plan_xy=STRAIGHT_PATH, ego_vx_mps=ego_vx)
    frames.append({
      'tracks': [
        {
          'id': t.track_id,
          'tag': t.tag,
          'x': round(t.x, 2),
          'y': round(t.y, 2),
          'vx': round(t.vx, 2),
          'r': round(t.range_m, 1),
          'n': len(t.roles),
          'nf': all(r not in FORWARD_ROLES for r in t.roles),
          'alerts': [a['kind'] for a in alerts if a['track_id'] == t.track_id],
        }
        for t in tracks
        if t.confirmed and abs(t.x) <= 13.0 and abs(t.y) <= 13.0
      ],
      'alerts': [{'kind': a['kind'], 'id': a['track_id'], 'nf': a['non_forward_only']} for a in alerts],
    })
  return {'frames': frames, 'ego_square_m': 24.0}


if __name__ == '__main__':
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument('folder', type=Path)
  p.add_argument('rig', type=Path)
  p.add_argument('boxes', type=Path)
  p.add_argument('out', type=Path)
  p.add_argument('--overlay', type=Path, help='also write the tracks drawn on the Ground view')
  args = p.parse_args()
  args.out.write_text(json.dumps(evaluate_bridge(args.folder, args.rig, args.boxes), indent=2, allow_nan=False) + '\n')
  if args.overlay:
    args.overlay.write_text(json.dumps(bridge_overlay(args.folder, args.rig, args.boxes), separators=(',', ':'), allow_nan=False) + '\n')
