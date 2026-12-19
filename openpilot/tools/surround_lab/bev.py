"""Passive vehicle-frame BEV lifting, cross-camera fusion, tracking, and sidecar alerts.

Vehicle axes are forward-left-up (x forward, y left, z up). Units are metres and seconds.
No vehicle interfaces, controller dependencies, or command outputs.
"""

import argparse
from dataclasses import dataclass, field
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from .detector import GROUPS
from .rig import View, load_rig, require

FORWARD_ROLES = frozenset({View.FRONT, View.FRONT_LEFT, View.FRONT_RIGHT})
DEFAULT_MATCH_RADIUS = {'vehicle': 4.0, 'person': 2.5}
DEFAULT_FUSE_RADIUS = {'vehicle': 3.0, 'person': 1.4}
DEFAULT_MAX_SPEED = {'vehicle': 35.0, 'person': 6.0}
DEFAULT_EGO_FOOTPRINT = (-2.2, 3.8, -1.35, 1.35)  # (x_min, x_max, y_min, y_max) around rear-axle origin


@dataclass(frozen=True)
class Detection3D:
  role: View
  tag: str
  label: str
  confidence: float
  x: float
  y: float
  range_m: float
  box: tuple[float, float, float, float]


@dataclass(frozen=True)
class FusedObject:
  tag: str
  x: float
  y: float
  confidence: float
  roles: tuple[View, ...]
  votes: int


@dataclass
class _Track:
  track_id: int
  tag: str
  pos: np.ndarray
  vel: np.ndarray
  confidence: float
  hits: int = 1
  misses: int = 0
  last_ts: int = 0
  roles: set[View] = field(default_factory=set)


@dataclass(frozen=True)
class EgoTrack:
  track_id: int
  tag: str
  x: float
  y: float
  vx: float
  vy: float
  range_m: float
  bearing_deg: float
  confidence: float
  hits: int
  misses: int
  confirmed: bool
  roles: tuple[View, ...]
  sigma_m: float | None = None
  age_s: float = 0.
  visibility: str = 'observed'


def _distort_norm(camera, u, v):
  if camera.lens == 'fisheye':
    k1, k2, k3, k4 = camera.coeffs
    r = float(np.hypot(u, v))
    if r <= 1e-12:
      return u, v
    t = float(np.arctan(r))
    td = t * (1 + t * t * (k1 + t * t * (k2 + t * t * (k3 + t * t * k4))))
    scale = td / r
    return u * scale, v * scale
  if camera.lens == 'brown':
    k1, k2, p1, p2, k3 = camera.coeffs
    r2 = u * u + v * v
    k = 1 + r2 * (k1 + r2 * (k2 + k3 * r2))
    return u * k + 2 * p1 * u * v + p2 * (r2 + 2 * u * u), v * k + p1 * (r2 + 2 * v * v) + 2 * p2 * u * v
  return u, v


def _undistort_pixel(camera, px, py):
  vy = (py - camera.K[1, 2]) / camera.K[1, 1]
  ux = (px - camera.K[0, 2] - camera.K[0, 1] * vy) / camera.K[0, 0]
  if camera.lens == 'pinhole':
    return float(ux), float(vy)
  # Fixed-point inversion matches Camera.project distortion equations.
  u, v = float(ux), float(vy)
  for _ in range(12):
    du, dv = _distort_norm(camera, u, v)
    err_u, err_v = ux - du, vy - dv
    u += 0.8 * err_u
    v += 0.8 * err_v
    if abs(err_u) + abs(err_v) < 1e-7:
      break
  return u, v


def unproject_ground(camera, u, v, *, min_range_m=0.5, max_range_m=45.0):
  """Intersect a pixel ray with the flat z=0 ground plane in vehicle frame."""
  require(0 < min_range_m < max_range_m <= 200.0, 'invalid range bounds')
  if not (np.isfinite(u) and np.isfinite(v)):
    return None
  nx, ny = _undistort_pixel(camera, float(u), float(v))
  ray_v = camera.vehicle_from_camera @ np.array([nx, ny, 1.0], dtype=float)
  if ray_v[2] >= -1e-3 or camera.center[2] <= 0.0:
    return None
  scale = -camera.center[2] / ray_v[2]
  if scale <= 0.0:
    return None
  pt = camera.center + scale * ray_v
  r = float(np.hypot(pt[0], pt[1]))
  if not (min_range_m <= r <= max_range_m):
    return None
  return float(pt[0]), float(pt[1]), r


def lift_frame(cameras, frame_packets, *, min_score=0.35, min_range_m=0.5, max_range_m=45.0, ego_box=DEFAULT_EGO_FOOTPRINT):
  """Lift bottom-center 2D detections from each camera onto the flat ego ground plane."""
  if ego_box is not None:
    ex0, ex1, ey0, ey1 = (float(v) for v in ego_box)
    require(ex0 < ex1 and ey0 < ey1, 'invalid ego_box')
  out = []
  for name, pkt in frame_packets.items():
    if name not in View.__members__:
      continue
    role = View[name]
    if role not in cameras:
      continue
    cam = cameras[role]
    for det in pkt.get('detections', ()):
      conf = float(det['confidence'])
      label = det['label']
      tag = GROUPS.get(label)
      if tag is None or conf < min_score:
        continue
      x1, y1, x2, y2 = (float(c) for c in det['box'])
      if not (x2 > x1 and y2 > y1):
        continue
      hit = unproject_ground(cam, 0.5 * (x1 + x2), y2, min_range_m=min_range_m, max_range_m=max_range_m)
      if hit is None:
        continue
      gx, gy, rng = hit
      if ego_box is not None and ex0 <= gx <= ex1 and ey0 <= gy <= ey1:
        continue
      out.append(Detection3D(role, tag, label, conf, gx, gy, rng, (x1, y1, x2, y2)))
  return out


def fuse_detections(detections, *, radii=None):
  """Cluster compatible detections across overlapping cameras in vehicle coordinates."""
  radii = DEFAULT_FUSE_RADIUS if radii is None else radii
  clusters = []
  for det in sorted(detections, key=lambda d: (-d.confidence, int(d.role))):
    lim = radii[det.tag]
    best = None
    best_dist = lim + 1e-9
    for idx, cl in enumerate(clusters):
      if cl['tag'] != det.tag:
        continue
      dist = float(np.hypot(det.x - cl['cx'], det.y - cl['cy']))
      if dist <= lim and dist < best_dist:
        best = idx
        best_dist = dist
    if best is None:
      clusters.append(
        {
          'tag': det.tag,
          'wsum': det.confidence,
          'wx': det.x * det.confidence,
          'wy': det.y * det.confidence,
          'cx': det.x,
          'cy': det.y,
          'max_conf': det.confidence,
          'roles': {det.role},
          'votes': 1,
        }
      )
    else:
      cl = clusters[best]
      cl['wsum'] += det.confidence
      cl['wx'] += det.x * det.confidence
      cl['wy'] += det.y * det.confidence
      cl['cx'] = cl['wx'] / cl['wsum']
      cl['cy'] = cl['wy'] / cl['wsum']
      cl['max_conf'] = max(cl['max_conf'], det.confidence)
      cl['roles'].add(det.role)
      cl['votes'] += 1
  return [FusedObject(cl['tag'], float(cl['cx']), float(cl['cy']), float(cl['max_conf']), tuple(sorted(cl['roles'])), cl['votes']) for cl in clusters]


def _match_points(track_xy, obs_xy, radius):
  if len(track_xy) == 0 or len(obs_xy) == 0:
    return []
  dists = np.linalg.norm(track_xy[:, None, :] - obs_xy[None, :, :], axis=-1)
  big = max(len(track_xy), len(obs_xy)) * (radius + 1.0) + 1.0
  scores = np.where(dists <= radius, big - dists, 0.0)
  ri, ci = linear_sum_assignment(scores, maximize=True)
  return [(int(r), int(c), float(dists[r, c])) for r, c in zip(ri, ci, strict=True) if scores[r, c] > 0]


class BevTracker:
  """Constant-velocity multi-frame tracker in world frame (with pose) or ego frame."""

  def __init__(self, *, min_hits=2, max_misses=3, alpha=0.55, beta=0.35, gate_radii=None):
    require(min_hits >= 1 and max_misses >= 0 and 0 < alpha <= 1 and 0 <= beta <= 1, 'invalid tracker parameters')
    self.min_hits = min_hits
    self.max_misses = max_misses
    self.alpha = alpha
    self.beta = beta
    self.gate_radii = DEFAULT_MATCH_RADIUS if gate_radii is None else gate_radii
    self._tracks: list[_Track] = []
    self._next_id = 1
    self._last_ts = None

  def step(self, timestamp_ns, observations, ego_pose=None):
    require(type(timestamp_ns) is int and timestamp_ns >= 0, 'expected integer ns timestamp')
    if self._last_ts is not None:
      require(timestamp_ns > self._last_ts, 'tracker timestamp must increase')
    dt = 0.0 if self._last_ts is None else (timestamp_ns - self._last_ts) * 1e-9
    self._last_ts = timestamp_ns

    if ego_pose is None:
      world_r = np.eye(3)
      world_t = np.zeros(3)
    else:
      world_r, world_t = ego_pose
      world_r = np.asarray(world_r, dtype=float)
      world_t = np.asarray(world_t, dtype=float)
      require(world_r.shape == (3, 3) and world_t.shape == (3,), 'bad ego pose')

    for tr in self._tracks:
      tr.pos = tr.pos + tr.vel * min(dt, 1.0)
      tr.misses += 1

    obs_world = []
    for o in observations:
      p_w = world_r[:2, :2] @ np.array([o.x, o.y], dtype=float) + world_t[:2]
      obs_world.append((o, p_w))

    matched_obs = set()
    for tag in ('vehicle', 'person'):
      t_idx = [i for i, tr in enumerate(self._tracks) if tr.tag == tag]
      o_idx = [i for i, (o, _) in enumerate(obs_world) if o.tag == tag]
      if not t_idx or not o_idx:
        continue
      t_xy = np.asarray([self._tracks[i].pos for i in t_idx])
      o_xy = np.asarray([obs_world[i][1] for i in o_idx])
      for ti, oi, _ in _match_points(t_xy, o_xy, self.gate_radii[tag]):
        tr = self._tracks[t_idx[ti]]
        obs, p_w = obs_world[o_idx[oi]]
        residual = p_w - tr.pos
        step_dt = (timestamp_ns - tr.last_ts) * 1e-9
        if tr.hits == 1:
          tr.pos = p_w.copy()
          if 1e-3 < step_dt <= 1.0:
            cand = residual / step_dt
            speed = float(np.linalg.norm(cand))
            cap = DEFAULT_MAX_SPEED[tag]
            tr.vel = cand * (cap / speed) if speed > cap else cand
        else:
          tr.pos = tr.pos + self.alpha * residual
          if 1e-3 < step_dt <= 1.0:
            cand = tr.vel + self.beta * (residual / step_dt)
            speed = float(np.linalg.norm(cand))
            cap = DEFAULT_MAX_SPEED[tag]
            tr.vel = cand * (cap / speed) if speed > cap else cand
        tr.confidence = max(obs.confidence, 0.7 * tr.confidence)
        tr.hits += 1
        tr.misses = 0
        tr.last_ts = timestamp_ns
        tr.roles.update(obs.roles)
        matched_obs.add(o_idx[oi])

    for i, (obs, p_w) in enumerate(obs_world):
      if i in matched_obs:
        continue
      self._tracks.append(
        _Track(
          track_id=self._next_id,
          tag=obs.tag,
          pos=p_w.copy(),
          vel=np.zeros(2),
          confidence=obs.confidence,
          last_ts=timestamp_ns,
          roles=set(obs.roles),
        )
      )
      self._next_id += 1

    self._tracks = [tr for tr in self._tracks if tr.misses <= self.max_misses]

    ego_tracks = []
    for tr in self._tracks:
      rel = world_r[:2, :2].T @ (tr.pos - world_t[:2])
      vel_e = world_r[:2, :2].T @ tr.vel
      rng = float(np.hypot(rel[0], rel[1]))
      bearing = float(np.rad2deg(np.arctan2(-rel[1], rel[0]))) % 360.0
      ego_tracks.append(
        EgoTrack(
          track_id=tr.track_id,
          tag=tr.tag,
          x=float(rel[0]),
          y=float(rel[1]),
          vx=float(vel_e[0]),
          vy=float(vel_e[1]),
          range_m=rng,
          bearing_deg=bearing,
          confidence=float(tr.confidence),
          hits=tr.hits,
          misses=tr.misses,
          confirmed=tr.hits >= self.min_hits,
          roles=tuple(sorted(tr.roles)),
        )
      )
    return ego_tracks


def evaluate_sidecar(
  tracks,
  plan_xy=None,
  *,
  ego_vx_mps=0.0,
  corridor_half_width_m=1.8,
  rear_cone_range_m=18.0,
  rear_closing_mps=1.0,
  blind_spot_x=(-8.0, 2.5),
  blind_spot_y=(1.6, 5.5),
):
  """Passive read-only alerts comparing confirmed BEV tracks against an optional forward plan.

  Coordinates are forward-left-up (+x ahead, +y left). Returns advisory dicts only.
  """
  alerts = []
  pts = None
  if plan_xy is not None:
    arr = np.asarray(plan_xy, dtype=float)
    require(arr.ndim == 2 and arr.shape[1] == 2 and len(arr) >= 1 and np.isfinite(arr).all(), 'invalid plan_xy')
    pts = np.vstack(([0.0, 0.0], arr))

  for tr in tracks:
    if not tr.confirmed:
      continue
    non_forward_only = all(r not in FORWARD_ROLES for r in tr.roles)
    base = {
      'track_id': tr.track_id,
      'tag': tr.tag,
      'x_m': round(tr.x, 3),
      'y_m': round(tr.y, 3),
      'vx_mps': round(tr.vx, 3),
      'range_m': round(tr.range_m, 3),
      'roles': [r.name for r in tr.roles],
      'non_forward_only': non_forward_only,
    }
    if pts is not None and tr.x > 0.5:
      pad = 0.9 if tr.tag == 'vehicle' else 0.5
      p = np.array([tr.x, tr.y])
      min_d = float('inf')
      for a, b in itertools.pairwise(pts):
        seg = b - a
        denom = float(seg @ seg)
        t = 0.0 if denom < 1e-8 else float(np.clip(((p - a) @ seg) / denom, 0.0, 1.0))
        min_d = min(min_d, float(np.linalg.norm(p - (a + t * seg))))
      if min_d <= corridor_half_width_m + pad:
        alerts.append({**base, 'kind': 'front_conflict', 'clearance_m': round(min_d, 3)})

    if blind_spot_x[0] <= tr.x <= blind_spot_x[1] and blind_spot_y[0] <= abs(tr.y) <= blind_spot_y[1]:
      kind = 'blind_spot_left' if tr.y > 0 else 'blind_spot_right'
      alerts.append({**base, 'kind': kind})

    closing_vx = tr.vx - float(ego_vx_mps)
    if tr.x < -1.0 and abs(tr.y) <= 2.2 and tr.range_m <= rear_cone_range_m and closing_vx >= rear_closing_mps:
      alerts.append({**base, 'closing_vx_mps': round(closing_vx, 3), 'kind': 'rear_approach'})

  return alerts


def evaluate_av2_bev(folder, rig_path, boxes_path, *, min_score=0.35):
  """Evaluate ground-plane BEV fusion & tracking on a labeled AV2 7-camera replay."""
  from .av2_score import LAYOUTS, sweeps

  cameras = load_rig(rig_path)
  payload = json.loads(Path(boxes_path).read_text())
  poses, ref = sweeps(Path(folder))
  clocks = {role: np.asarray([f[role.name]['ns'] for f in payload['frames']]) for role in cameras}
  sorted_sweeps = sorted(ref.items())

  results = {}
  for layout_name, allowed in LAYOUTS.items():
    sub_cams = {k: v for k, v in cameras.items() if k in allowed}
    tracker = BevTracker(min_hits=2, max_misses=3)
    raw_count = 0
    fused_count = 0
    gt_total = 0
    matched_total = 0
    errors = []
    seen_gt = set()
    matched_gt = set()
    sidecar_counts = {}
    sidecar_non_forward = 0
    sidecar_total = 0
    prev_pose = None
    for ts, actors in sorted_sweeps:
      pkt = {}
      for role in sub_cams:
        idx = int(np.argmin(np.abs(clocks[role] - ts)))
        if abs(int(clocks[role][idx]) - ts) <= 26_000_000:
          pkt[role.name] = payload['frames'][idx][role.name]
      raw = lift_frame(sub_cams, pkt, min_score=min_score)
      fused = fuse_detections(raw)
      raw_count += len(raw)
      fused_count += len(fused)
      world_r, world_t = poses[ts]
      ego_vx = 0.0
      if prev_pose is not None:
        prev_ts, prev_t = prev_pose
        dt = (int(ts) - prev_ts) * 1e-9
        if dt > 1e-3:
          ego_vx = float((world_r.T @ (world_t - prev_t))[0] / dt)
      prev_pose = (int(ts), world_t)
      ego_tracks = tracker.step(int(ts), fused, ego_pose=(world_r, world_t))
      alerts = evaluate_sidecar(
        ego_tracks,
        plan_xy=[[5.0, 0.0], [10.0, 0.0], [15.0, 0.0], [20.0, 0.0], [25.0, 0.0]],
        ego_vx_mps=ego_vx,
      )
      for a in alerts:
        sidecar_counts[a['kind']] = sidecar_counts.get(a['kind'], 0) + 1
        sidecar_total += 1
        if a['non_forward_only']:
          sidecar_non_forward += 1

      # Ground-truth ego centers in same 3..35 m ring (av2_score sweeps already filters 3..35 m).
      for tag in ('vehicle', 'person'):
        gt_items = []
        for uuid, (gtag, verts) in actors.items():
          if gtag != tag:
            continue
          center_w = verts[-1]
          center_e = world_r.T @ (center_w - world_t)
          gt_items.append((uuid, center_e[:2]))
          seen_gt.add(uuid)
          gt_total += 1
        obs_items = [o for o in fused if o.tag == tag]
        if gt_items and obs_items:
          gt_xy = np.asarray([p for _, p in gt_items])
          obs_xy = np.asarray([[o.x, o.y] for o in obs_items])
          for gi, _, dist in _match_points(gt_xy, obs_xy, DEFAULT_MATCH_RADIUS[tag]):
            matched_total += 1
            matched_gt.add(gt_items[gi][0])
            errors.append(dist)

    results[layout_name] = {
      'sweeps': len(sorted_sweeps),
      'raw_ground_hits': raw_count,
      'fused_objects': fused_count,
      'dedup_removed': raw_count - fused_count,
      'gt_observations': gt_total,
      'matched_observations': matched_total,
      'recall': round(matched_total / max(gt_total, 1), 4),
      'gt_tracks': len(seen_gt),
      'matched_tracks': len(matched_gt),
      'median_loc_error_m': round(float(np.median(errors)), 3) if errors else None,
      'p90_loc_error_m': round(float(np.quantile(errors, 0.9)), 3) if errors else None,
      'sidecar_alerts_total': sidecar_total,
      'sidecar_alerts_by_kind': sidecar_counts,
      'sidecar_non_forward_only': sidecar_non_forward,
    }
  return {'layouts': results, 'note': 'Flat-ground bottom-center projection vs cuboid center on one AV2 bridge clip. Advisory only; no vehicle control.'}


def evaluate_ring_study_bev(manifest_path, raw_dir, results_dir, *, min_score=0.35):
  """Pool single-sweep BEV fusion, deduplication, and full-ring recall across disjoint AV2 logs.

  R01..R20 sweeps are spaced 2 s apart, so this omits temporal velocity tracking and measures
  single-sweep ego-frame geometry and static blind-spot occupancy only.
  """
  from .av2_score import LAYOUTS, sweeps

  roster = json.loads(Path(manifest_path).read_text())
  raw_root = Path(raw_dir).resolve()
  res_root = Path(results_dir)
  spec_root = Path(manifest_path).parent
  require(len({x['record'] for x in roster.values()}) == len(roster), 'repeated record')

  totals = {}
  for layout_name, allowed in LAYOUTS.items():
    raw_count = 0
    fused_count = 0
    gt_total = 0
    matched_total = 0
    errors = []
    gt_tracks = 0
    matched_tracks = 0
    blind_spot_hits = 0
    blind_spot_non_fwd = 0
    per_record = []
    sweep_count = 0
    for code, item in sorted(roster.items()):
      folder = (raw_root / item['record']).resolve()
      require(folder.is_relative_to(raw_root), 'bad recording path')
      cameras = load_rig(spec_root / code / 'rig.json')
      sub_cams = {k: v for k, v in cameras.items() if k in allowed}
      payload = json.loads((res_root / code / 'boxes.json').read_text())
      poses, ref = sweeps(folder)
      ann_ts = np.asarray(sorted(ref))
      rec_raw = 0
      rec_fused = 0
      rec_gt = 0
      rec_matched = 0
      seen_gt = set()
      hit_gt = set()
      for frame in payload['frames']:
        front_ts = int(frame['FRONT']['ns'])
        idx = int(np.argmin(np.abs(ann_ts - front_ts)))
        ts = int(ann_ts[idx])
        if abs(ts - front_ts) > 26_000_000:
          continue
        sweep_count += 1
        pkt = {role.name: frame[role.name] for role in sub_cams if role.name in frame}
        raw = lift_frame(sub_cams, pkt, min_score=min_score)
        fused = fuse_detections(raw)
        rec_raw += len(raw)
        rec_fused += len(fused)
        for obj in fused:
          if -8.0 <= obj.x <= 2.5 and 1.6 <= abs(obj.y) <= 5.5:
            blind_spot_hits += 1
            if all(r not in FORWARD_ROLES for r in obj.roles):
              blind_spot_non_fwd += 1
        world_r, world_t = poses[ts]
        actors = ref[ts]
        for tag in ('vehicle', 'person'):
          gt_items = []
          for uuid, (gtag, verts) in actors.items():
            if gtag != tag:
              continue
            ce = world_r.T @ (verts[-1] - world_t)
            gt_items.append((uuid, ce[:2]))
            seen_gt.add(uuid)
            rec_gt += 1
          obs_items = [o for o in fused if o.tag == tag]
          if gt_items and obs_items:
            gt_xy = np.asarray([p for _, p in gt_items])
            obs_xy = np.asarray([[o.x, o.y] for o in obs_items])
            for gi, _, dist in _match_points(gt_xy, obs_xy, DEFAULT_MATCH_RADIUS[tag]):
              rec_matched += 1
              hit_gt.add(gt_items[gi][0])
              errors.append(dist)
      raw_count += rec_raw
      fused_count += rec_fused
      gt_total += rec_gt
      matched_total += rec_matched
      gt_tracks += len(seen_gt)
      matched_tracks += len(hit_gt)
      per_record.append({'code': code, 'matched': rec_matched, 'gt': rec_gt, 'raw': rec_raw, 'fused': rec_fused})

    totals[layout_name] = {
      'records': len(roster),
      'sweeps': sweep_count,
      'raw_ground_hits': raw_count,
      'fused_objects': fused_count,
      'dedup_removed': raw_count - fused_count,
      'dedup_rate': round((raw_count - fused_count) / max(raw_count, 1), 4),
      'gt_observations': gt_total,
      'matched_observations': matched_total,
      'recall': round(matched_total / max(gt_total, 1), 4),
      'gt_tracks': gt_tracks,
      'matched_tracks': matched_tracks,
      'median_loc_error_m': round(float(np.median(errors)), 3) if errors else None,
      'p90_loc_error_m': round(float(np.quantile(errors, 0.9)), 3) if errors else None,
      'static_blind_spot_hits': blind_spot_hits,
      'static_blind_spot_non_forward_only': blind_spot_non_fwd,
      'by_record': per_record,
    }

  # Paired recording-level bootstrap for recall gain (all_seven vs forward_three, forward_plus_rear vs forward_three).
  rng = np.random.default_rng(357)
  n_rec = len(roster)
  draws = rng.integers(n_rec, size=(10000, n_rec))
  arr = {k: np.asarray([[r['matched'], r['gt']] for r in totals[k]['by_record']], dtype=float) for k in ('forward_three', 'forward_plus_rear', 'all_seven')}
  increments = {}
  for label, base, other in [
    ('rear_pair', 'forward_three', 'forward_plus_rear'),
    ('side_pair', 'forward_plus_rear', 'all_seven'),
    ('sides_and_rear', 'forward_three', 'all_seven'),
  ]:
    a_sum = arr[other][draws].sum(axis=1)
    b_sum = arr[base][draws].sum(axis=1)
    good = a_sum[:, 1] > 0
    sims = 100.0 * (a_sum[good, 0] - b_sum[good, 0]) / a_sum[good, 1]
    gain = 100.0 * (arr[other][:, 0].sum() - arr[base][:, 0].sum()) / arr[other][:, 1].sum()
    gains_in = int((arr[other][:, 0] > arr[base][:, 0]).sum())
    increments[label] = {
      'gain_pp': round(float(gain), 3),
      'gains_in': gains_in,
      'recording_bootstrap_95_pp': [round(float(x), 3) for x in np.quantile(sims, [0.025, 0.975])],
    }
  for k in totals:
    del totals[k]['by_record']
  return {
    'records': n_rec,
    'layouts': totals,
    'increments': increments,
    'note': 'Single-sweep flat-ground projection across 20 disjoint AV2 logs (full 360 deg 3-35 m ring; no tracking across 2 s spacing).',
  }


def export_bridge_bev_overlay(folder, rig_path, boxes_path, *, min_score=0.35):
  """Export per-frame confirmed BEV tracks and passive sidecar alerts for Drive-Lab Ground view."""
  import pyarrow.feather as ft
  from .av2_score import rotation, vec

  cameras = load_rig(rig_path)
  payload = json.loads(Path(boxes_path).read_text())
  pose_rows = ft.read_table(Path(folder) / 'city_SE3_egovehicle.feather').to_pylist()
  pose_ts = np.asarray([int(r['timestamp_ns']) for r in pose_rows])
  pose_r = [rotation(r) for r in pose_rows]
  pose_t = [vec(r) for r in pose_rows]

  tracker = BevTracker(min_hits=2, max_misses=3)
  prev_pose = None
  frames = []
  for frame in payload['frames']:
    ts = int(frame['FRONT']['ns'])
    pi = int(np.argmin(np.abs(pose_ts - ts)))
    world_r, world_t = pose_r[pi], pose_t[pi]
    ego_vx = 0.0
    if prev_pose is not None:
      prev_ts, prev_t = prev_pose
      dt = (ts - prev_ts) * 1e-9
      if dt > 1e-3:
        ego_vx = float((world_r.T @ (world_t - prev_t))[0] / dt)
    prev_pose = (ts, world_t)
    raw = lift_frame(cameras, frame, min_score=min_score)
    fused = fuse_detections(raw)
    ego_tracks = tracker.step(ts, fused, ego_pose=(world_r, world_t))
    alerts = evaluate_sidecar(ego_tracks, plan_xy=[[5.0, 0.0], [10.0, 0.0], [15.0, 0.0], [20.0, 0.0], [25.0, 0.0]], ego_vx_mps=ego_vx)
    alert_map = {}
    for a in alerts:
      alert_map.setdefault(a['track_id'], []).append(a['kind'])
    frames.append(
      {
        'tracks': [
          {
            'id': tr.track_id,
            'tag': tr.tag,
            'x': round(tr.x, 2),
            'y': round(tr.y, 2),
            'vx': round(tr.vx, 2),
            'r': round(tr.range_m, 1),
            'n': len(tr.roles),
            'nf': all(r not in FORWARD_ROLES for r in tr.roles),
            'alerts': alert_map.get(tr.track_id, []),
          }
          for tr in ego_tracks
          if tr.confirmed and abs(tr.x) <= 13.0 and abs(tr.y) <= 13.0
        ],
        'alerts': [{'kind': a['kind'], 'id': a['track_id'], 'nf': a['non_forward_only']} for a in alerts],
      }
    )
  return {'frames': frames, 'ego_square_m': 24.0}


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument('folder', type=Path)
  p.add_argument('rig', type=Path)
  p.add_argument('boxes', type=Path)
  p.add_argument('--out', type=Path)
  args = p.parse_args()
  report = evaluate_av2_bev(args.folder, args.rig, args.boxes)
  text = json.dumps(report, indent=2, allow_nan=False) + '\n'
  if args.out:
    args.out.write_text(text)
  else:
    print(text, end='')


if __name__ == '__main__':
  main()
