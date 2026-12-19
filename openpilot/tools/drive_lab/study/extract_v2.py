"""Extract 450 strictly disjoint AV2 train clips (RGB + frozen Scarab + stratified Springbok)
plus matching RGB + Scarab features for all 125 frozen test cases (C, E, S).

Zero-leakage guarantees:
  - Strictly excludes every recording in Set E (val), Set S (train), and R01..R20 (val).
  - Enriches the disjoint training pool with unseen signal-color-ranked candidates from
    `study/signal_candidates.json` (strictly excluding Set S's 32 recordings).
  - Decodes `rgb_narrow` directly from the exact 6-plane YUV_I420 narrow tensor fed to Scarab,
    guaranteeing identical pixels/FOV across C, E, S, and disjoint train clips.
  - Also extracts `rgb_upper` (upper 55% of full-FOV front_center) for controlled FOV diagnostics.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import onnxruntime as ort

ADV = Path(__file__).resolve().parents[1]
if str(ADV) not in sys.path:
  sys.path.insert(0, str(ADV))

from openpilot.common.transformations.model import medmodel_intrinsics, sbigmodel_intrinsics
from openpilot.selfdrive.modeld.constants import Meta, ModelConstants as C
from openpilot.selfdrive.modeld.parse_model_outputs import Parser
from openpilot.tools.trajectory_lab.av2_packets import CAMERAS, projection
from openpilot.tools.trajectory_lab.compare import HORIZONS, session, xy

from study.probe_extract import (
  HIDDEN_SLICE,
  RAW,
  SLICES,
  _encode_bytes,
  _ensure_calibration,
  _http_session,
  _s3_bytes,
  _s3_list,
  load_pose_table,
  optimal_braking_decel,
  pose_path_local,
  pose_speed,
  run_scarab_features,
  scout_disjoint_train_candidates,
)

PROBE_V2 = ADV / 'study/probe_v2'

QUOTAS_V2 = {
  'sig_stop': 110,
  'sig_move': 110,
  'stop': 65,
  'depart': 55,
  'hold_still': 30,
  'slowdown': 40,
  'cruise': 40,
}

# Stratified 160-clip subset for Frozen-Springbok (16,384-d) vs Frozen-Scarab (512-d) head-to-head comparison.
SPRINGBOK_QUOTAS = {
  'sig_stop': 35,
  'sig_move': 30,
  'stop': 30,
  'depart': 25,
  'hold_still': 15,
  'slowdown': 15,
  'cruise': 10,
}


def yuv6_to_rgb128x256(plane6: np.ndarray) -> np.ndarray:
  """Reconstruct full 256x512 I420 -> RGB and resize to 128x256 uint8 (matches cv2 BGR2YUV_I420 exactly)."""
  assert plane6.shape == (6, 128, 256) and plane6.dtype == np.uint8
  y = np.empty((256, 512), dtype=np.uint8)
  y[0::2, 0::2] = plane6[0]
  y[1::2, 0::2] = plane6[1]
  y[0::2, 1::2] = plane6[2]
  y[1::2, 1::2] = plane6[3]
  i420 = np.vstack([y, plane6[4].reshape(64, 512), plane6[5].reshape(64, 512)])
  rgb = cv2.cvtColor(i420, cv2.COLOR_YUV2RGB_I420)
  return cv2.resize(rgb, (256, 128), interpolation=cv2.INTER_AREA)


def upper_fov_rgb_from_bgr(bgr: np.ndarray) -> np.ndarray:
  """Extract upper 55% of full-FOV front camera as 96x256 RGB uint8 for signal-FOV diagnostic."""
  h = bgr.shape[0]
  crop = bgr[: int(round(h * 0.55)), :]
  rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
  return cv2.resize(rgb, (256, 96), interpolation=cv2.INTER_AREA)


def springbok_session(weights: Path):
  o = ort.SessionOptions()
  o.intra_op_num_threads = 6
  o.inter_op_num_threads = 1
  o.log_severity_level = 3
  return ort.InferenceSession(
    str(weights / 'big_driving_supercombo.onnx'),
    o,
    providers=['CoreMLExecutionProvider', 'CPUExecutionProvider'],
  )


def run_springbok_features(net, parser, pairs):
  """Run frozen Springbok on 41-frame uint8 packet and return 16,384-d hidden + 64-d parsed + plan."""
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
  vec = out[names.index('outputs')]  # (1, 18452)
  raw = {k: vec[:, sl].copy() for k, sl in SLICES.items()}
  parsed = parser.parse_outputs(raw)

  plan = parsed['plan'][0]
  plan_xy = xy(np.column_stack([np.interp(HORIZONS, C.T_IDXS, c) for c in plan[:, :2].T]))
  plan_speeds = np.linalg.norm(plan[:, 3:5], axis=1)
  plan_v_grid = np.interp(np.arange(0.0, 6.0), C.T_IDXS, plan_speeds)
  segs = np.linalg.norm(np.diff(np.vstack(([0.0, 0.0], plan_xy)), axis=0), axis=1)

  lead_prob = parsed['lead_prob'][0]
  lead0 = parsed['lead'][0, 0, 0]
  lead0_std = parsed['lead_stds'][0, 0, 0]
  lead0_v_end = float(parsed['lead'][0, 0, 5, 2])
  closing_v = max(float(plan_v_grid[0]) - float(lead0[2]), 0.5)
  lead0_ttc = float(np.clip(lead0[0] / closing_v, 0.0, 20.0)) if lead0[0] > 0.0 else 20.0
  meta = parsed['meta'][0]
  pose = parsed['pose'][0]

  parsed_vec = np.concatenate(
    [
      plan_xy.ravel(),
      plan_v_grid,
      [float(plan[0, 6]), float(np.interp(1.0, C.T_IDXS, plan[:, 6])), float(np.min(plan[:, 6])), float(np.mean(plan[:20, 6]))],
      [float(segs[0]), float(segs[-1]), float(segs[0] - segs[-1]), float(np.sum(segs))],
      lead_prob,
      lead0,
      lead0_std,
      [lead0_v_end, lead0_ttc],
      meta[Meta.ENGAGED],
      meta[Meta.BRAKE_PRESS][:3],
      meta[Meta.HARD_BRAKE_3][:2],
      meta[Meta.HARD_BRAKE_5][:2],
      meta[Meta.BRAKE_DISENGAGE][:2],
      meta[Meta.GAS_PRESS][:3],
      pose[:2],
      parsed['action'][0],
      parsed['desire_state'][0],
    ]
  ).astype(np.float32)

  hidden_16k = vec[0, 2066 : 2066 + 16384].astype(np.float16).copy()
  return {'sp_hidden': hidden_16k, 'sp_parsed': parsed_vec, 'sp_xy': plan_xy.astype(np.float32)}


def fetch_clip_packet_with_rgb(sess, rec, target_sec, *, exact_stamp=None):
  """Fetch 41 aligned narrow/wide frames into memory, encode Scarab uint8 packet + full-FOV upper RGB."""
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
  if exact_stamp is not None:
    order = np.argsort(np.abs(fc - int(exact_stamp)))
  else:
    order = np.argsort(np.abs(fc_sec - target_sec))
  chosen = None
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
    chosen = (j, window, st_times)
    break
  if chosen is None:
    return None

  j, fc_win, st_win = chosen
  t0 = float((int(fc_win[-1]) - epoch) * 1e-9)
  obs_xy = pose_path_local(t, p, yaw, t0)
  from e2e_planner.causal import past_speed
  obs_v0 = past_speed(t, p, t0)

  keys = []
  for idx_f, (f_ts, s_ts) in enumerate(zip(fc_win, st_win, strict=True)):
    keys.append((stamps['ring_front_center'][int(f_ts)], 0, idx_f == 40))
    keys.append((stamps['stereo_front_left'][int(s_ts)], 1, False))

  def _dl(item):
    key, side, keep_raw = item
    blob = _s3_bytes(sess, key)
    enc = _encode_bytes(blob, transforms[side])
    if keep_raw:
      bgr = cv2.imdecode(np.frombuffer(blob, dtype=np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
      return enc, upper_fov_rgb_from_bgr(bgr)
    return enc, None

  with ThreadPoolExecutor(max_workers=12) as pool:
    out_dl = list(pool.map(_dl, keys))

  frames = np.empty((41, 2, 6, 128, 256), dtype=np.uint8)
  rgb_upper = None
  for i in range(41):
    frames[i, 0] = out_dl[2 * i][0]
    frames[i, 1] = out_dl[2 * i + 1][0]
    if out_dl[2 * i][1] is not None:
      rgb_upper = out_dl[2 * i][1]
  assert rgb_upper is not None
  rgb_narrow = np.stack([yuv6_to_rgb128x256(frames[20, 0]), yuv6_to_rgb128x256(frames[40, 0])])

  return {
    'frames': frames,
    'rgb_narrow': rgb_narrow,
    'rgb_upper': rgb_upper,
    'anchor': int(j),
    'stamp': int(fc_win[-1]),
    't0': t0,
    'obs_xy': obs_xy.astype(np.float32),
    'obs_v0': obs_v0,
  }


def extract_frozen_tests_rgb():
  """Extract narrow RGB (from exact sealed .npy YUV) and full-FOV upper RGB for all 125 frozen test cases."""
  PROBE_V2.mkdir(parents=True, exist_ok=True)
  out_npz = PROBE_V2 / 'test_rgb.npz'
  if out_npz.is_file():
    print('Frozen test RGB already cached:', out_npz, flush=True)
    return

  te_meta = json.loads((ADV / 'study/probe/test_meta.json').read_text())
  sel_e = json.loads((ADV / 'study/selection.json').read_text())
  idx_e = json.loads((ADV / 'study/task/sealed/index.json').read_text())
  sel_s = json.loads((ADV / 'study/signals/selection.json').read_text())
  idx_s = json.loads((ADV / 'study/signals/task/sealed/index.json').read_text())

  sealed_dirs = {
    'C': ADV / 'bench/task/sealed',
    'E': ADV / 'study/task/sealed',
    'S': ADV / 'study/signals/task/sealed',
  }
  narrows, uppers = [], []
  for c in te_meta['cases']:
    st, cid = c['study'], c['case']
    pairs = np.load(sealed_dirs[st] / f'{cid}.npy', allow_pickle=False, mmap_mode='r')
    rn = np.stack([yuv6_to_rgb128x256(pairs[20, 0]), yuv6_to_rgb128x256(pairs[40, 0])])
    narrows.append(rn)
    if st in ('E', 'S'):
      rec = sel_e[cid]['record'] if st == 'E' else sel_s[cid]['record']
      stamp = int(idx_e[cid]['stamp'] if st == 'E' else idx_s[cid]['stamp'])
      jpg = RAW / rec / 'sensors/cameras/ring_front_center' / f'{stamp}.jpg'
      bgr = cv2.imread(str(jpg), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
      assert bgr is not None, f'missing {jpg}'
      uppers.append(upper_fov_rgb_from_bgr(bgr))
    else:
      # For openpilot CI clips C, use upper 65% of the narrow frame itself.
      crop = rn[1, :84, :]
      uppers.append(cv2.resize(crop, (256, 96), interpolation=cv2.INTER_AREA))

  np.savez_compressed(out_npz, rgb_narrow=np.stack(narrows), rgb_upper=np.stack(uppers))
  print(f'Saved frozen test RGB ({len(narrows)} cases) to {out_npz}', flush=True)


def extract_disjoint_v2(include_springbok=True):
  PROBE_V2.mkdir(parents=True, exist_ok=True)
  cache_npz = PROBE_V2 / 'train_v2.npz'
  cache_meta = PROBE_V2 / 'train_v2_meta.json'
  sp_npz = PROBE_V2 / 'train_springbok.npz'
  sp_meta = PROBE_V2 / 'train_springbok_meta.json'

  by_regime, forbidden = scout_disjoint_train_candidates()
  # Add disjoint signal_candidates.json as Priority-1 regimes (`sig_stop`, `sig_move`)!
  sig_cands = json.loads((ADV / 'study/signal_candidates.json').read_text())
  sig_by_reg = {'sig_stop': [], 'sig_move': []}
  for item in sig_cands:
    rec = item['record']
    if rec in forbidden:
      continue
    key = 'sig_stop' if item['group'] == 'stop' else 'sig_move'
    sig_by_reg[key].append((rec, None, int(item['stamp'])))

  all_cands = {
    'sig_stop': sig_by_reg['sig_stop'],
    'sig_move': sig_by_reg['sig_move'],
    **{k: [(r, sec, None) for r, sec in v] for k, v in by_regime.items()},
  }
  print('Disjoint v2 candidate pool:', {k: len(v) for k, v in all_cands.items()}, flush=True)

  done_rows = []
  arr_keys = ('hidden', 'feat_delta1s', 'feat_delta2s', 'parsed', 'scarab_xy', 'obs_xy', 'obs_v0', 'opt_decel', 'rgb_narrow', 'rgb_upper')
  done_arr = {k: [] for k in arr_keys}
  if cache_npz.is_file() and cache_meta.is_file():
    done_rows = json.loads(cache_meta.read_text())['clips']
    z = np.load(cache_npz)
    for k in arr_keys:
      done_arr[k] = list(z[k])
    print(f'Resuming v2 from {len(done_rows)} clips', flush=True)

  sp_rows = []
  sp_arr = {k: [] for k in ('sp_hidden', 'sp_parsed', 'sp_xy', 'train_v2_idx')}
  if sp_npz.is_file() and sp_meta.is_file():
    sp_rows = json.loads(sp_meta.read_text())['clips']
    sz = np.load(sp_npz)
    for k in sp_arr:
      sp_arr[k] = list(sz[k])
    print(f'Resuming Springbok train subset from {len(sp_rows)} clips', flush=True)

  used_recs = {r['record'] for r in done_rows}
  assert not (used_recs & forbidden), 'LEAKAGE DETECTED!'
  counts = {k: sum(r['regime'] == k for r in done_rows) for k in QUOTAS_V2}
  sp_counts = {k: sum(r['regime'] == k for r in sp_rows) for k in SPRINGBOK_QUOTAS}

  rng = np.random.default_rng(20261219)
  shuffled = {reg: [items[i] for i in rng.permutation(len(items))] for reg, items in all_cands.items()}

  weights = Path(os.environ['MODELS'])
  scarab = session(weights, 'Scarab', threads=6)
  sp_net = springbok_session(weights) if include_springbok else None
  parser = Parser()
  sess = _http_session()
  cv2.setNumThreads(1)
  t_start = time.time()

  def _save(compress=False):
    saver = np.savez_compressed if compress else np.savez
    saver(cache_npz, **{k: np.asarray(v) for k, v in done_arr.items()})
    cache_meta.write_text(
      json.dumps(
        {
          'seed': 20261219,
          'quotas': QUOTAS_V2,
          'counts': counts,
          'total': len(done_rows),
          'disjoint_verified': True,
          'clips': done_rows,
        },
        indent=2,
      )
      + '\n'
    )
    if sp_rows:
      saver(sp_npz, **{k: np.asarray(v) for k, v in sp_arr.items()})
      sp_meta.write_text(
        json.dumps(
          {
            'quotas': SPRINGBOK_QUOTAS,
            'counts': sp_counts,
            'total': len(sp_rows),
            'clips': sp_rows,
          },
          indent=2,
        )
        + '\n'
      )

  order_regs = ('sig_stop', 'sig_move', 'hold_still', 'depart', 'stop', 'slowdown', 'cruise')
  for reg in order_regs:
    quota = QUOTAS_V2[reg]
    for rec, target_sec, exact_stamp in shuffled[reg]:
      if counts[reg] >= quota:
        break
      if rec in used_recs or rec in forbidden:
        continue
      try:
        pkt = fetch_clip_packet_with_rgb(sess, rec, target_sec, exact_stamp=exact_stamp)
      except Exception as e:
        print(f'  skip {rec} ({reg}): {e}', flush=True)
        continue
      if pkt is None:
        continue

      feat = run_scarab_features(scarab, parser, pkt['frames'])
      opt_a, opt_ade = optimal_braking_decel(feat['scarab_xy'], pkt['obs_xy'])
      obs_last = float(np.linalg.norm(pkt['obs_xy'][4] - pkt['obs_xy'][3]))
      obs_x5 = float(pkt['obs_xy'][4, 0])

      clip_idx = len(done_rows)
      for k in ('hidden', 'feat_delta1s', 'feat_delta2s', 'parsed', 'scarab_xy'):
        done_arr[k].append(feat[k])
      done_arr['obs_xy'].append(pkt['obs_xy'])
      done_arr['obs_v0'].append(np.float32(pkt['obs_v0']))
      done_arr['opt_decel'].append(np.float32(opt_a))
      done_arr['rgb_narrow'].append(pkt['rgb_narrow'])
      done_arr['rgb_upper'].append(pkt['rgb_upper'])

      row = {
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
      done_rows.append(row)
      used_recs.add(rec)
      counts[reg] += 1

      if sp_net is not None and sp_counts[reg] < SPRINGBOK_QUOTAS[reg]:
        sf = run_springbok_features(sp_net, parser, pkt['frames'])
        sp_arr['sp_hidden'].append(sf['sp_hidden'])
        sp_arr['sp_parsed'].append(sf['sp_parsed'])
        sp_arr['sp_xy'].append(sf['sp_xy'])
        sp_arr['train_v2_idx'].append(np.int32(clip_idx))
        sp_rows.append({**row, 'train_v2_idx': clip_idx})
        sp_counts[reg] += 1

      if len(done_rows) % 25 == 0:
        _save(compress=False)
        elapsed = time.time() - t_start
        print(
          f'v2 {len(done_rows)}/{sum(QUOTAS_V2.values())} | sp {len(sp_rows)}/{sum(SPRINGBOK_QUOTAS.values())} | '
          f'counts={counts} | {elapsed:.1f}s',
          flush=True,
        )

  _save(compress=True)
  assert not ({r['record'] for r in done_rows} & forbidden), 'FINAL LEAKAGE CHECK FAILED'
  print(f'DONE v2: {len(done_rows)} clips, Springbok subset: {len(sp_rows)} clips in {time.time() - t_start:.1f}s', flush=True)


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument('--no-springbok', action='store_true')
  args = p.parse_args()
  extract_frozen_tests_rgb()
  extract_disjoint_v2(include_springbok=not args.no_springbok)


if __name__ == '__main__':
  main()
