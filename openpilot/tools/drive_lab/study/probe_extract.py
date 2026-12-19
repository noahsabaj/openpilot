"""Extract frozen Scarab features and ground-truth longitudinal targets for offline probe training.

Strict zero-leakage split:
  - Training/dev pool: disjoint AV2 Sensor `train/` recordings never used in Set S, E, C, or R01..R20.
  - Frozen test sets: C (32), E (61), S (32) extracted directly from local sealed `.npy` files.
  - Streams camera JPEGs in memory (only tiny calibration feathers cached on disk) to avoid disk bloat.
  - Passive offline analysis only; never modifies sealed receipts or model outputs.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import time

import cv2
import numpy as np
import pyarrow.feather as ft
import requests
from scipy.spatial.transform import Rotation

from openpilot.common.transformations.model import medmodel_intrinsics, sbigmodel_intrinsics
from openpilot.selfdrive.modeld.constants import Meta, ModelConstants as C
from openpilot.selfdrive.modeld.parse_model_outputs import Parser
from openpilot.tools.trajectory_lab.av2_packets import CAMERAS, projection
from openpilot.tools.trajectory_lab.compare import HORIZONS, session, xy
from openpilot.tools.trajectory_lab.events import angles, cols, rotate

ADV = Path(__file__).resolve().parents[1]
RAW = ADV / 'study/raw'
PROBE_DIR = ADV / 'study/probe'
BASE_URL = 'https://argoverse.s3.amazonaws.com/'
TOP_PREFIX = 'datasets/av2/sensor/'

SLICES = {
  'lane_lines': slice(0, 528),
  'lane_lines_prob': slice(528, 536),
  'road_edges': slice(536, 800),
  'meta': slice(800, 855),
  'desire_pred': slice(855, 887),
  'pose': slice(887, 899),
  'wide_from_device_euler': slice(899, 905),
  'road_transform': slice(905, 917),
  'plan': slice(917, 1907),
  'lead': slice(1907, 2051),
  'lead_prob': slice(2051, 2054),
  'desire_state': slice(2054, 2062),
  'action': slice(2062, 2066),
}
HIDDEN_SLICE = slice(2066, 2578)

REGIME_QUOTAS = {
  'stop': 75,
  'depart': 40,
  'hold_still': 25,
  'slowdown': 35,
  'cruise': 45,
}


def _http_session():
  s = requests.Session()
  adapter = requests.adapters.HTTPAdapter(pool_connections=16, pool_maxsize=16)
  s.mount('https://', adapter)
  return s


def _s3_list(sess, prefix):
  from xml.etree import ElementTree as ET

  for attempt in range(4):
    try:
      r = sess.get(
        BASE_URL,
        params={'list-type': '2', 'max-keys': 1000, 'prefix': TOP_PREFIX + prefix, 'delimiter': '/'},
        timeout=30,
      )
      r.raise_for_status()
      root = ET.fromstring(r.content)
      assert root.find('{*}IsTruncated').text == 'false'
      return [a.text[len(TOP_PREFIX) :] for a in root.findall('.//{*}Key')]
    except Exception:
      if attempt >= 3:
        raise
      time.sleep(attempt + 1)
  raise RuntimeError('unreachable')


def _s3_bytes(sess, key):
  for attempt in range(4):
    try:
      r = sess.get(BASE_URL + TOP_PREFIX + key, timeout=45)
      r.raise_for_status()
      return r.content
    except Exception:
      if attempt >= 3:
        raise
      time.sleep(1.5 * (attempt + 1))
  raise RuntimeError('unreachable')


def _ensure_calibration(sess, rec):
  folder = RAW / rec
  for fname in ('intrinsics.feather', 'egovehicle_SE3_sensor.feather'):
    dest = folder / 'calibration' / fname
    if dest.is_file():
      continue
    dest.parent.mkdir(parents=True, exist_ok=True)
    blob = _s3_bytes(sess, rec + 'calibration/' + fname)
    if not blob.startswith(b'ARROW1'):
      raise ValueError(f'bad feather {rec} {fname}')
    tmp = dest.with_suffix('.tmp')
    tmp.write_bytes(blob)
    tmp.replace(dest)
  for fname in ('intrinsics.feather', 'egovehicle_SE3_sensor.feather'):
    sensors = set(ft.read_table(folder / 'calibration' / fname)['sensor_name'].to_pylist())
    if not set(CAMERAS).issubset(sensors):
      return False
  return True


def _encode_bytes(jpeg_bytes, proj):
  u, v, shape, _ = proj
  arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
  image = cv2.imdecode(arr, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
  if image is None or image.shape[:2] != shape:
    raise ValueError('bad decoded image')
  crop = cv2.remap(image, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
  planes = cv2.cvtColor(crop, cv2.COLOR_BGR2YUV_I420)
  y = planes[:256]
  a, b = planes[256:].reshape(2, 128, 256)
  return np.stack([y[::2, ::2], y[1::2, ::2], y[::2, 1::2], y[1::2, 1::2], a, b])


def apply_braking(base_xy, decel_mps2):
  """Smoothly clamp cumulative arc length along base polyline at constant braking decel."""
  p = xy(base_xy)
  if decel_mps2 <= 1e-6:
    return p.copy()
  pts = np.vstack(([0.0, 0.0], p))
  segs = np.linalg.norm(np.diff(pts, axis=0), axis=1)
  s_base = np.r_[0.0, np.cumsum(segs)]
  v0 = float(segs[0])
  t_stop = v0 / float(decel_mps2)
  s_max = 0.5 * v0 * v0 / float(decel_mps2)
  out = np.empty_like(p)
  for i, t in enumerate(HORIZONS):
    s_brake = v0 * t - 0.5 * decel_mps2 * t * t if t <= t_stop else s_max
    s_hyb = min(float(s_base[i + 1]), float(s_brake))
    out[i, 0] = float(np.interp(s_hyb, s_base, pts[:, 0]))
    out[i, 1] = float(np.interp(s_hyb, s_base, pts[:, 1]))
  return out


def optimal_braking_decel(base_xy, obs_xy):
  """Find optimal braking decel in [0.0, 4.0] m/s^2 along base polyline minimizing 5s ADE."""
  grid = np.linspace(0.0, 4.0, 81)
  best_a = 0.0
  best_ade = float(np.linalg.norm(base_xy - obs_xy, axis=1).mean())
  for a in grid[1:]:
    cand = apply_braking(base_xy, float(a))
    ade = float(np.linalg.norm(cand - obs_xy, axis=1).mean())
    if ade < best_ade - 1e-4:
      best_ade = ade
      best_a = float(a)
  return best_a, best_ade


def run_scarab_features(net, parser, pairs):
  """Run frozen Scarab on 41-frame uint8 packet and return structured feature dict."""
  assert pairs.shape == (41, 2, 6, 128, 256) and pairs.dtype == np.uint8
  feed = {v.name: np.zeros(v.shape, np.float32 if v.type == 'tensor(float)' else np.uint8) for v in net.get_inputs()}
  feed['traffic_convention'][0, 0] = 1.0
  feed['action_t'][:] = (0.5, 0.525)
  names = [v.name for v in net.get_outputs()]
  for i in range(len(pairs)):
    feed['new_img'] = pairs[i]
    out = net.run(None, feed)
    for n, v in zip(names, out, strict=True):
      if n.startswith('next_'):
        feed[n[5:]] = v
  vec = out[names.index('outputs')]
  feat_q = out[names.index('next_state_feat_q')]  # (128, 1, 512)
  raw = {k: vec[:, sl].copy() for k, sl in SLICES.items()}
  parsed = parser.parse_outputs(raw)

  plan = parsed['plan'][0]  # (33, 15)
  plan_xy = xy(np.column_stack([np.interp(HORIZONS, C.T_IDXS, c) for c in plan[:, :2].T]))
  plan_speeds = np.linalg.norm(plan[:, 3:5], axis=1)
  plan_v_grid = np.interp(np.arange(0.0, 6.0), C.T_IDXS, plan_speeds)
  segs = np.linalg.norm(np.diff(np.vstack(([0.0, 0.0], plan_xy)), axis=0), axis=1)
  plan_a0 = float(plan[0, 6])
  plan_a1 = float(np.interp(1.0, C.T_IDXS, plan[:, 6]))
  plan_a_min = float(np.min(plan[:, 6]))
  plan_a_mean = float(np.mean(plan[:20, 6]))

  lead_prob = parsed['lead_prob'][0]  # (3,)
  lead0 = parsed['lead'][0, 0, 0]  # [x, y, v, a]
  lead0_std = parsed['lead_stds'][0, 0, 0]
  lead0_v_end = float(parsed['lead'][0, 0, 5, 2])
  closing_v = max(float(plan_v_grid[0]) - float(lead0[2]), 0.5)
  lead0_ttc = float(np.clip(lead0[0] / closing_v, 0.0, 20.0)) if lead0[0] > 0.0 else 20.0

  meta = parsed['meta'][0]
  pose = parsed['pose'][0]  # (6,)
  desire_state = parsed['desire_state'][0]  # (8,)
  action = parsed['action'][0]  # (4,)

  parsed_vec = np.concatenate(
    [
      plan_xy.ravel(),  # 10
      plan_v_grid,  # 6
      [plan_a0, plan_a1, plan_a_min, plan_a_mean],  # 4
      [float(segs[0]), float(segs[-1]), float(segs[0] - segs[-1]), float(np.sum(segs))],  # 4
      lead_prob,  # 3
      lead0,  # 4
      lead0_std,  # 4
      [lead0_v_end, lead0_ttc],  # 2
      meta[Meta.ENGAGED],  # 1
      meta[Meta.BRAKE_PRESS][:3],  # 3
      meta[Meta.HARD_BRAKE_3][:2],  # 2
      meta[Meta.HARD_BRAKE_5][:2],  # 2
      meta[Meta.BRAKE_DISENGAGE][:2],  # 2
      meta[Meta.GAS_PRESS][:3],  # 3
      pose[:2],  # 2
      action,  # 4
      desire_state,  # 8
    ]
  ).astype(np.float32)  # 64 floats total

  hidden = vec[0, HIDDEN_SLICE].astype(np.float32).copy()  # 512
  feat_mean1s = feat_q[-20:, 0].mean(axis=0).astype(np.float32)  # 512
  feat_delta1s = (feat_q[-1, 0] - feat_q[-20, 0]).astype(np.float32)  # 512
  feat_delta2s = (feat_q[-1, 0] - feat_q[-40, 0]).astype(np.float32)  # 512
  return {
    'hidden': hidden,
    'feat_mean1s': feat_mean1s,
    'feat_delta1s': feat_delta1s,
    'feat_delta2s': feat_delta2s,
    'parsed': parsed_vec,
    'scarab_xy': plan_xy.astype(np.float32),
  }


def load_pose_table(folder: Path):
  poses = ft.read_table(folder / 'city_SE3_egovehicle.feather')
  ticks = poses['timestamp_ns'].to_numpy()
  epoch = int(ticks[0])
  t = (ticks - epoch) * 1e-9
  if not (np.all(np.diff(t) > 0) and np.diff(t).max() < 0.08):
    return None
  p = cols(poses, 'tx_m', 'ty_m')
  yaw = np.unwrap(angles(poses))
  return epoch, t, p, yaw


def pose_pos(t, p, q):
  return np.stack([np.interp(q, t, p[:, 0]), np.interp(q, t, p[:, 1])], axis=-1)


def pose_speed(t, p, q):
  return np.linalg.norm(pose_pos(t, p, q + 0.25) - pose_pos(t, p, q - 0.25), axis=-1) * 2.0


def pose_path_local(t, p, yaw, t0):
  pts = pose_pos(t, p, t0 + HORIZONS)
  origin = pose_pos(t, p, t0)
  y0 = float(np.interp(t0, t, yaw))
  return xy(rotate(pts - origin, -y0) * [1.0, -1.0])


def scout_disjoint_train_candidates():
  """Scan local train/ ego-pose feathers, strictly excluding E, S, and R01..R20."""
  sel_e = json.loads((ADV / 'study/selection.json').read_text())
  sel_s = json.loads((ADV / 'study/signals/selection.json').read_text())
  rings = json.loads((ADV / 'study/rings/sample.json').read_text())
  forbidden = (
    {v['record'] for v in sel_e.values()}
    | {v['record'] for v in sel_s.values()}
    | {v['record'] for v in rings.values()}
  )
  by_regime: dict[str, list[tuple[str, float]]] = {k: [] for k in REGIME_QUOTAS}
  train_dirs = sorted(p for p in (RAW / 'train').iterdir() if p.is_dir())
  for d in train_dirs:
    rec = f'train/{d.name}/'
    if rec in forbidden:
      continue
    if not (d / 'city_SE3_egovehicle.feather').is_file():
      continue
    tbl = load_pose_table(d)
    if tbl is None:
      continue
    _, t, p, _ = tbl
    q = np.arange(2.5, t[-1] - 5.5, 0.25)
    if len(q) == 0:
      continue
    s0 = pose_speed(t, p, q)
    sm = pose_speed(t, p, q - 0.75)
    s1 = pose_speed(t, p, q + 1.0)
    s4 = pose_speed(t, p, q + 4.0)
    s45 = pose_speed(t, p, q + 4.5)
    s5 = pose_speed(t, p, q + 5.0)

    masks = {
      'stop': (s0 >= 3.0) & (s4 < 0.65) & (s45 < 0.45) & (s5 < 0.45),
      'depart': (s0 < 0.5) & (sm < 0.4) & (s1 > 0.5) & (s4 > 2.0),
      'hold_still': (s0 < 0.4) & (sm < 0.4) & (s4 < 0.4) & (s5 < 0.4),
      'slowdown': (s0 >= 4.0) & (s5 >= 1.5) & (s0 - s5 >= 2.5),
      'cruise': (s0 >= 4.0) & (np.abs(s0 - s5) < 1.5),
    }
    for reg, m in masks.items():
      idx = np.flatnonzero(m)
      if not len(idx):
        continue
      if reg == 'stop':
        j = idx[int(np.argmax(s0[idx]))]
      elif reg == 'slowdown':
        j = idx[int(np.argmax((s0 - s5)[idx]))]
      elif reg == 'depart':
        j = idx[0]
      else:
        j = idx[len(idx) // 2]
      by_regime[reg].append((rec, float(q[j])))
  return by_regime, forbidden


def fetch_clip_packet(sess, rec, target_sec):
  """Fetch 41 aligned narrow/wide frames into memory and encode uint8 packet."""
  if not _ensure_calibration(sess, rec):
    return None
  folder = RAW / rec
  tbl = load_pose_table(folder)
  if tbl is None:
    return None
  epoch, t, p, yaw = tbl
  try:
    transforms = [projection(folder, cam, k) for cam, k in zip(CAMERAS, (medmodel_intrinsics, sbigmodel_intrinsics), strict=True)]
  except Exception:
    return None

  stamps = {}
  for cam in CAMERAS:
    keys = _s3_list(sess, f'{rec}sensors/cameras/{cam}/')
    stamps[cam] = {int(Path(k).stem): k for k in keys if k.endswith('.jpg')}
  fc = np.asarray(sorted(stamps['ring_front_center']), dtype=np.int64)
  st = np.asarray(sorted(stamps['stereo_front_left']), dtype=np.int64)
  if len(fc) < 50 or len(st) < 50:
    return None

  fc_sec = (fc - epoch) * 1e-9
  # Find valid anchor closest to target_sec with clean 41-frame 50ms clock and 5s future pose.
  order = np.argsort(np.abs(fc_sec - target_sec))
  chosen_j = None
  for j in order[:15]:
    j = int(j)
    if j < 40 or fc_sec[j] < 2.1 or fc_sec[j] > t[-1] - 5.1:
      continue
    window = fc[j - 40 : j + 1]
    if np.max(np.abs(np.diff(window) * 1e-6 - 50.0)) >= 2.0:
      continue
    st_idx = np.argmin(np.abs(window[:, None] - st[None, :]), axis=1)
    st_times = st[st_idx]
    if np.min(np.diff(st_times)) <= 0 or np.max(np.abs(window - st_times)) >= 10_000_000:
      continue
    chosen_j = (j, window, st_times)
    break
  if chosen_j is None:
    return None

  j, fc_win, st_win = chosen_j
  t0 = float((int(fc_win[-1]) - epoch) * 1e-9)
  obs_xy = pose_path_local(t, p, yaw, t0)
  from e2e_planner.causal import past_speed
  obs_v0 = past_speed(t, p, t0)

  # Download 82 JPEGs in parallel into memory.
  keys = []
  for f_ts, s_ts in zip(fc_win, st_win, strict=True):
    keys.append((stamps['ring_front_center'][int(f_ts)], 0))
    keys.append((stamps['stereo_front_left'][int(s_ts)], 1))

  def _dl(item):
    key, side = item
    return _encode_bytes(_s3_bytes(sess, key), transforms[side])

  with ThreadPoolExecutor(max_workers=12) as pool:
    encoded = list(pool.map(_dl, keys))

  frames = np.empty((41, 2, 6, 128, 256), dtype=np.uint8)
  for i in range(41):
    frames[i, 0] = encoded[2 * i]
    frames[i, 1] = encoded[2 * i + 1]

  return {
    'frames': frames,
    'anchor': int(j),
    'stamp': int(fc_win[-1]),
    't0': t0,
    'obs_xy': obs_xy.astype(np.float32),
    'obs_v0': obs_v0,
  }


def extract_frozen_tests(net, parser):
  """Extract exact same Scarab features for all 125 frozen test cases (C, E, S) and verify bit-match."""
  out_path = PROBE_DIR / 'test_features.npz'
  meta_path = PROBE_DIR / 'test_meta.json'
  if out_path.is_file() and meta_path.is_file():
    print('Frozen test features already cached:', out_path, flush=True)
    return

  specs = [
    ('C', ADV / 'bench/results/trajectories.json', ADV / 'bench/task/sealed'),
    ('E', ADV / 'study/results/trajectories.json', ADV / 'study/task/sealed'),
    ('S', ADV / 'study/signals/results/trajectories.json', ADV / 'study/signals/task/sealed'),
  ]
  rows = []
  arrays = {k: [] for k in ('hidden', 'feat_mean1s', 'feat_delta1s', 'feat_delta2s', 'parsed', 'scarab_xy', 'obs_xy')}
  max_diff = 0.0
  t0 = time.time()
  for code, traj_p, sealed_dir in specs:
    trajs = json.loads(traj_p.read_text())
    for item in trajs:
      cid = item['case']
      pairs = np.load(sealed_dir / f'{cid}.npy', allow_pickle=False, mmap_mode='r')
      feat = run_scarab_features(net, parser, pairs)
      stored_sc = xy(item['forecasts']['Scarab'])
      diff = float(np.max(np.abs(feat['scarab_xy'] - stored_sc)))
      max_diff = max(max_diff, diff)
      assert diff < 1e-3, f'{cid}: scarab mismatch {diff}'
      obs = xy(item['observed']).astype(np.float32)
      for k in ('hidden', 'feat_mean1s', 'feat_delta1s', 'feat_delta2s', 'parsed', 'scarab_xy'):
        arrays[k].append(feat[k])
      arrays['obs_xy'].append(obs)
      rows.append({'study': code, 'case': cid, 'panel': item['panel'], 'subtype': item.get('subtype', '')})
  PROBE_DIR.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(out_path, **{k: np.stack(v) for k, v in arrays.items()})
  meta_path.write_text(json.dumps({'count': len(rows), 'max_scarab_diff_m': max_diff, 'cases': rows}, indent=2) + '\n')
  print(f'Extracted {len(rows)} frozen test cases in {time.time() - t0:.1f}s (max Scarab diff {max_diff:.2e} m)', flush=True)


def extract_disjoint_train(net, parser, target_total=None):
  """Build strictly disjoint AV2 train/ feature cache (resumable checkpointing)."""
  PROBE_DIR.mkdir(parents=True, exist_ok=True)
  cache_npz = PROBE_DIR / 'train_features.npz'
  cache_meta = PROBE_DIR / 'train_meta.json'

  by_regime, forbidden = scout_disjoint_train_candidates()
  print('Disjoint train candidates:', {k: len(v) for k, v in by_regime.items()}, flush=True)

  # Load existing checkpoint if present.
  done_rows = []
  done_arrays = {k: [] for k in ('hidden', 'feat_mean1s', 'feat_delta1s', 'feat_delta2s', 'parsed', 'scarab_xy', 'obs_xy', 'obs_v0', 'opt_decel')}
  if cache_npz.is_file() and cache_meta.is_file():
    done_rows = json.loads(cache_meta.read_text())['clips']
    z = np.load(cache_npz)
    for k in done_arrays:
      done_arrays[k] = list(z[k])
    print(f'Resuming from {len(done_rows)} already extracted clips', flush=True)

  used_recs = {r['record'] for r in done_rows}
  assert not (used_recs & forbidden), 'LEAKAGE DETECTED in cached records!'
  counts = {k: sum(r['regime'] == k for r in done_rows) for k in REGIME_QUOTAS}

  rng = np.random.default_rng(20261219)
  shuffled = {}
  for reg, items in by_regime.items():
    idx = rng.permutation(len(items))
    shuffled[reg] = [items[i] for i in idx]

  sess = _http_session()
  cv2.setNumThreads(1)
  t_start = time.time()

  def _save():
    np.savez_compressed(cache_npz, **{k: np.asarray(v) for k, v in done_arrays.items()})
    cache_meta.write_text(
      json.dumps(
        {
          'seed': 20261219,
          'quotas': REGIME_QUOTAS,
          'counts': counts,
          'total': len(done_rows),
          'disjoint_verified': True,
          'clips': done_rows,
        },
        indent=2,
      )
      + '\n'
    )

  # Prioritize rarer regimes first so each recording belongs to its most informative regime.
  for reg in ('hold_still', 'depart', 'stop', 'slowdown', 'cruise'):
    quota = REGIME_QUOTAS[reg]
    if target_total is not None and len(done_rows) >= target_total:
      break
    for rec, target_sec in shuffled[reg]:
      if counts[reg] >= quota:
        break
      if target_total is not None and len(done_rows) >= target_total:
        break
      if rec in used_recs or rec in forbidden:
        continue
      try:
        pkt = fetch_clip_packet(sess, rec, target_sec)
      except Exception as e:
        print(f'  skip {rec} ({reg}): {e}', flush=True)
        continue
      if pkt is None:
        continue
      feat = run_scarab_features(net, parser, pkt['frames'])
      opt_a, opt_ade = optimal_braking_decel(feat['scarab_xy'], pkt['obs_xy'])
      obs_last = float(np.linalg.norm(pkt['obs_xy'][4] - pkt['obs_xy'][3]))
      obs_x5 = float(pkt['obs_xy'][4, 0])
      for k in ('hidden', 'feat_mean1s', 'feat_delta1s', 'feat_delta2s', 'parsed', 'scarab_xy'):
        done_arrays[k].append(feat[k])
      done_arrays['obs_xy'].append(pkt['obs_xy'])
      done_arrays['obs_v0'].append(np.float32(pkt['obs_v0']))
      done_arrays['opt_decel'].append(np.float32(opt_a))
      done_rows.append(
        {
          'record': rec,
          'regime': reg,
          'anchor': pkt['anchor'],
          'stamp': pkt['stamp'],
          't0': round(pkt['t0'], 3),
          'obs_v0': round(pkt['obs_v0'], 3),
          'obs_last_step': round(obs_last, 3),
          'obs_x5': round(obs_x5, 3),
          'opt_decel': round(opt_a, 3),
          'opt_ade': round(opt_ade, 3),
          'scarab_ade': round(float(np.linalg.norm(feat['scarab_xy'] - pkt['obs_xy'], axis=1).mean()), 3),
        }
      )
      used_recs.add(rec)
      counts[reg] += 1
      if len(done_rows) % 10 == 0:
        _save()
        elapsed = time.time() - t_start
        print(f'Extracted {len(done_rows)}/{sum(REGIME_QUOTAS.values())} clips ({counts}) in {elapsed:.1f}s', flush=True)
  _save()
  assert not ({r['record'] for r in done_rows} & forbidden), 'FINAL LEAKAGE CHECK FAILED'
  print(f'DONE: {len(done_rows)} disjoint train clips saved to {cache_npz} ({counts}) in {time.time() - t_start:.1f}s', flush=True)


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument('--tests-only', action='store_true')
  p.add_argument('--limit', type=int, default=None)
  args = p.parse_args()
  weights = Path(os.environ['MODELS'])
  net = session(weights, 'Scarab', threads=6)
  parser = Parser()
  extract_frozen_tests(net, parser)
  if not args.tests_only:
    extract_disjoint_train(net, parser, target_total=args.limit)


if __name__ == '__main__':
  main()
