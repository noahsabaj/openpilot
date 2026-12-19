"""360-degree surround BEV sidecar study on the 12 AV2 E/conflict cases.

Downloads the 7 ring cameras at 10 Hz over [-2.0 s, 0.0 s] before each E/conflict decision time,
runs YOLOX-S + bev.py lifting/fusion/tracking/sidecar alerts under four camera layouts
(center, forward_three, forward_plus_rear, all_seven), and measures:
  1. Conflict-actor detection & lead-time advantage before t=0 across camera layouts.
  2. Full 360 deg (3-35 m) actor recall and localization error across all 12 conflict clips.
  3. Passive sidecar alerts against Scarab's and Springbok's actual t=0 plans.

Advisory offline research only; never modifies sealed study receipts or outputs.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import cv2
import numpy as np
import pyarrow.feather as ft
import requests
from scipy.spatial.transform import Rotation

from openpilot.tools.surround_lab.av2 import AV_NAMES, prepare as prepare_rig
from openpilot.tools.surround_lab.av2_score import LAYOUTS, sweeps as load_sweeps
from openpilot.tools.surround_lab.bev import (
  DEFAULT_MATCH_RADIUS,
  FORWARD_ROLES,
  BevTracker,
  _match_points,
  evaluate_sidecar,
  fuse_detections,
  lift_frame,
)
from openpilot.tools.surround_lab.detector import Detector
from openpilot.tools.surround_lab.replay import read_image
from openpilot.tools.surround_lab.rig import View, load_rig
from openpilot.tools.trajectory_lab.events import Scene

ADV = Path(__file__).resolve().parents[1]
RAW = ADV / 'study/raw'
WORK = ADV / 'study/conflict_rings'
OUT = ADV / '../../outputs/Drive-Lab/results/surround'
BASE_URL = 'https://argoverse.s3.amazonaws.com/'
TOP_PREFIX = 'datasets/av2/sensor/'
WEIGHTS = ADV / 'view/detection/yolox_s.onnx'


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


def _download_one(sess, key):
  dest = RAW / key
  if dest.is_file():
    return dest
  dest.parent.mkdir(parents=True, exist_ok=True)
  for attempt in range(4):
    try:
      r = sess.get(BASE_URL + TOP_PREFIX + key, timeout=45)
      r.raise_for_status()
      if key.endswith('.jpg') and not r.content.startswith(b'\xff\xd8'):
        raise ValueError('bad jpeg')
      tmp = dest.with_suffix('.tmp')
      tmp.write_bytes(r.content)
      tmp.replace(dest)
      return dest
    except Exception:
      if attempt >= 3:
        raise
      time.sleep(1.5 * (attempt + 1))
  raise RuntimeError('unreachable')


def prepare_conflict_case(sess, case_id, rec, anchor_stamp):
  """Fetch 7 ring cameras at ~10 Hz over [anchor - 2.0s, anchor] and build rig + frame index."""
  case_dir = WORK / case_id
  case_dir.mkdir(parents=True, exist_ok=True)
  index_path = case_dir / 'frames.json'
  rig_path = case_dir / 'rig.json'
  folder = RAW / rec

  if index_path.is_file() and rig_path.is_file():
    return json.loads(index_path.read_text()), rig_path

  # List timestamps for all 7 ring cameras.
  cam_stamps = {}
  for cam in AV_NAMES:
    keys = _s3_list(sess, f'{rec}sensors/cameras/{cam}/')
    cam_stamps[cam] = {int(Path(k).stem): k for k in keys if k.endswith('.jpg')}

  fc_all = np.asarray(sorted(cam_stamps['ring_front_center']), dtype=np.int64)
  # Select front_center frames in [anchor - 2.05s, anchor + 0.01s] at 10 Hz (every 2nd 20 Hz frame ending at anchor).
  idx_anchor = int(np.argmin(np.abs(fc_all - anchor_stamp)))
  assert abs(int(fc_all[idx_anchor]) - anchor_stamp) < 2_000_000, f'{case_id}: anchor stamp mismatch'
  fc_indices = list(range(max(0, idx_anchor - 40), idx_anchor + 1, 2))
  if fc_indices[-1] != idx_anchor:
    fc_indices.append(idx_anchor)

  frames = []
  to_fetch = []
  for fidx in fc_indices:
    ref_ts = int(fc_all[fidx])
    entry = {'rel_s': round((ref_ts - anchor_stamp) * 1e-9, 3), 'ref_ns': ref_ts, 'cams': {}}
    for cam, role in AV_NAMES.items():
      ts_arr = np.asarray(sorted(cam_stamps[cam]), dtype=np.int64)
      nearest = int(ts_arr[int(np.argmin(np.abs(ts_arr - ref_ts)))])
      if abs(nearest - ref_ts) <= 30_000_000:
        key = cam_stamps[cam][nearest]
        entry['cams'][role] = {'ns': nearest, 'key': key}
        to_fetch.append(key)
    frames.append(entry)

  with ThreadPoolExecutor(max_workers=12) as pool:
    list(pool.map(lambda k: _download_one(sess, k), sorted(set(to_fetch))))

  prepare_rig(folder, rig_path)
  payload = {'case': case_id, 'record': rec, 'anchor_ns': anchor_stamp, 'frames': frames}
  index_path.write_text(json.dumps(payload, indent=2) + '\n')
  return payload, rig_path


def run_detections(case_id, folder, rig_path, frame_index, net):
  """Run YOLOX-S on all 7 cameras for all sweeps of one conflict case (cached)."""
  out_path = WORK / case_id / 'boxes.json'
  if out_path.is_file():
    return json.loads(out_path.read_text())

  rig = load_rig(rig_path)
  specs = {View[k['role']]: k for k in json.loads(rig_path.read_text())['cameras']}
  out_frames = []
  for fr in frame_index['frames']:
    row = {'rel_s': fr['rel_s'], 'ref_ns': fr['ref_ns'], 'cameras': {}}
    for role_name, info in fr['cams'].items():
      role = View[role_name]
      cam = rig[role]
      img_path = RAW / info['key']
      im = read_image(img_path, cam, specs[role].get('source_size', [cam.width, cam.height]))
      dets = net(im)
      row['cameras'][role_name] = {'ns': info['ns'], 'detections': dets}
    out_frames.append(row)
  payload = {'case': case_id, 'model': 'YOLOX-S', 'frames': out_frames}
  out_path.write_text(json.dumps(payload, separators=(',', ':'), allow_nan=False) + '\n')
  return payload


def _plan_to_ego_flu(plan_xy):
  """Convert trajectory_lab (forward x, right y) to surround_lab FLU (forward x, left y)."""
  arr = np.asarray(plan_xy, dtype=float)
  return np.column_stack([arr[:, 0], -arr[:, 1]])


def evaluate_case(case_id, rec, anchor_ns, rig_path, boxes_payload, traj_row):
  folder = RAW / rec
  cameras = load_rig(rig_path)
  poses, ref = load_sweeps(folder)
  ann_ts = np.asarray(sorted(ref))

  # Identify the exact baseline-clipping conflict actor UUIDs from Scene.actors(t0).
  sc = Scene(folder)
  t0_s = sc.seconds(anchor_ns)
  actors_post = sc.actors(t0_s)
  clips = actors_post.clips(sc.baseline(t0_s))
  conflict_uuids = sorted(set(actors_post.ids[clips].tolist()))

  # Also get ego pose at every frame for accurate world-frame tracking.
  pose_rows = ft.read_table(folder / 'city_SE3_egovehicle.feather').to_pylist()
  pose_ts = np.asarray([int(r['timestamp_ns']) for r in pose_rows])
  pose_r = [Rotation.from_quat([r['qx'], r['qy'], r['qz'], r['qw']]).as_matrix() for r in pose_rows]
  pose_t = [np.array([r['tx_m'], r['ty_m'], r['tz_m']], dtype=float) for r in pose_rows]

  # Conflict actor geometry over [-2.0s, 0.0s].
  conflict_meta = []
  for u in conflict_uuids:
    m_pre = (sc.ids == u) & (sc.at >= t0_s - 2.05) & (sc.at <= t0_s + 0.05)
    lbl = str(sc.labels[sc.ids == u][0])
    if m_pre.any():
      pts = sc.local(t0_s, sc.ap[m_pre])  # x forward, y right
      brg_start = float(np.rad2deg(np.arctan2(pts[0, 1], pts[0, 0])))
      brg_end = float(np.rad2deg(np.arctan2(pts[-1, 1], pts[-1, 0])))
      r_start = float(np.hypot(pts[0, 0], pts[0, 1]))
      r_end = float(np.hypot(pts[-1, 0], pts[-1, 1]))
    else:
      brg_start = brg_end = r_start = r_end = None
    conflict_meta.append(
      {
        'uuid': u,
        'category': lbl,
        'range_start_m': round(r_start, 2) if r_start is not None else None,
        'range_t0_m': round(r_end, 2) if r_end is not None else None,
        'bearing_start_deg': round(brg_start, 1) if brg_start is not None else None,
        'bearing_t0_deg': round(brg_end, 1) if brg_end is not None else None,
      }
    )

  scarab_flu = _plan_to_ego_flu(traj_row['forecasts']['Scarab'])
  spring_flu = _plan_to_ego_flu(traj_row['forecasts']['Springbok'])

  layout_out = {}
  for layout_name, allowed in LAYOUTS.items():
    sub_cams = {k: v for k, v in cameras.items() if k in allowed}
    tracker = BevTracker(min_hits=2, max_misses=3)
    prev_pose = None
    gt_total = 0
    matched_total = 0
    errors = []
    conflict_sweeps_present = 0
    conflict_sweeps_matched = 0
    conflict_first_rel_s = None
    conflict_errors = []
    conflict_roles_seen = set()
    alerts_t0_scarab = []
    alerts_t0_spring = []
    alerts_any_window = {}
    alerts_non_forward_window = 0

    for fi, fr in enumerate(boxes_payload['frames']):
      ts = int(fr['ref_ns'])
      rel_s = float(fr['rel_s'])
      pkt = {r.name: fr['cameras'][r.name] for r in sub_cams if r.name in fr['cameras']}
      raw = lift_frame(sub_cams, pkt, min_score=0.35)
      fused = fuse_detections(raw)

      pi = int(np.argmin(np.abs(pose_ts - ts)))
      world_r, world_t = pose_r[pi], pose_t[pi]
      ego_vx = 0.0
      if prev_pose is not None:
        pts_prev, pt_prev = prev_pose
        dt = (ts - pts_prev) * 1e-9
        if dt > 1e-3:
          ego_vx = float((world_r.T @ (world_t - pt_prev))[0] / dt)
      prev_pose = (ts, world_t)
      ego_tracks = tracker.step(ts, fused, ego_pose=(world_r, world_t))

      # Passive sidecar alerts across the [-2s, 0s] approach window (forward corridor = 25m straight lookahead before t0, exact plan at t0).
      is_last = fi == len(boxes_payload['frames']) - 1
      if is_last:
        alerts_t0_scarab = evaluate_sidecar(ego_tracks, plan_xy=scarab_flu, ego_vx_mps=ego_vx)
        alerts_t0_spring = evaluate_sidecar(ego_tracks, plan_xy=spring_flu, ego_vx_mps=ego_vx)
        al_use = alerts_t0_scarab
      else:
        al_use = evaluate_sidecar(
          ego_tracks,
          plan_xy=[[5.0, 0.0], [10.0, 0.0], [15.0, 0.0], [20.0, 0.0], [25.0, 0.0]],
          ego_vx_mps=ego_vx,
        )
      for a in al_use:
        alerts_any_window[a['kind']] = alerts_any_window.get(a['kind'], 0) + 1
        if a['non_forward_only']:
          alerts_non_forward_window += 1

      # Match against GT 3..35 m ring actors AND specifically against conflict actor(s) (allowing up to 45 m for conflict actor).
      ai = int(np.argmin(np.abs(ann_ts - ts)))
      ats = int(ann_ts[ai])
      if abs(ats - ts) <= 55_000_000:
        wr_a, wt_a = poses[ats]
        actors = ref[ats]
        for tag in ('vehicle', 'person'):
          gt_items = []
          for uuid, (gtag, verts) in actors.items():
            if gtag != tag:
              continue
            ce = wr_a.T @ (verts[-1] - wt_a)
            gt_items.append((uuid, ce[:2]))
            gt_total += 1
          obs_items = [o for o in fused if o.tag == tag]
          if gt_items and obs_items:
            gt_xy = np.asarray([pt for _, pt in gt_items])
            obs_xy = np.asarray([[o.x, o.y] for o in obs_items])
            for gi, oi, dist in _match_points(gt_xy, obs_xy, DEFAULT_MATCH_RADIUS[tag]):
              matched_total += 1
              errors.append(dist)

        # Check conflict actor(s) directly using raw annotations (even if > 35 m, up to 45 m lift range).
        for cu in conflict_uuids:
          m_cu = (sc.ids == cu) & (np.abs(sc.at - sc.seconds(ts)) < 0.06)
          if not m_cu.any():
            continue
          j_cu = int(np.flatnonzero(m_cu)[0])
          pt_lr = sc.local(sc.seconds(ts), sc.ap[j_cu : j_cu + 1])[0]
          cx, cy = float(pt_lr[0]), float(-pt_lr[1])  # FLU
          rng = float(np.hypot(cx, cy))
          if rng > 45.0:
            continue
          conflict_sweeps_present += 1
          ctag = 'person' if sc.labels[j_cu] == 'PEDESTRIAN' else 'vehicle'
          cands = [o for o in fused if o.tag == ctag]
          best_d = 1e9
          best_o = None
          for o in cands:
            d = float(np.hypot(o.x - cx, o.y - cy))
            if d < best_d:
              best_d = d
              best_o = o
          if best_o is not None and best_d <= DEFAULT_MATCH_RADIUS[ctag] + 1.0:
            conflict_sweeps_matched += 1
            conflict_errors.append(best_d)
            conflict_roles_seen.update(r.name for r in best_o.roles)
            if conflict_first_rel_s is None:
              conflict_first_rel_s = rel_s

    layout_out[layout_name] = {
      'sweeps': len(boxes_payload['frames']),
      'gt_observations': gt_total,
      'matched_observations': matched_total,
      'recall': round(matched_total / max(gt_total, 1), 4),
      'median_loc_error_m': round(float(np.median(errors)), 3) if errors else None,
      'conflict_sweeps_present': conflict_sweeps_present,
      'conflict_sweeps_matched': conflict_sweeps_matched,
      'conflict_first_rel_s': conflict_first_rel_s,
      'conflict_median_err_m': round(float(np.median(conflict_errors)), 3) if conflict_errors else None,
      'conflict_roles': sorted(conflict_roles_seen),
      't0_scarab_alerts': alerts_t0_scarab,
      't0_springbok_alerts': alerts_t0_spring,
      'window_alert_counts': alerts_any_window,
      'window_non_forward_alerts': alerts_non_forward_window,
    }

  return {
    'case': case_id,
    'record': rec,
    'scarab_pass': bool(traj_row['diagnostics']['Scarab']['clear_and_progress']),
    'springbok_pass': bool(traj_row['diagnostics']['Springbok']['clear_and_progress']),
    'conflict_actors': conflict_meta,
    'layouts': layout_out,
  }


def render_markdown(report):
  lines = [
    '# 360° Surround BEV Sidecar on `E/conflict` (12 AV2 Cases)',
    '',
    'Evaluates passive 7-camera YOLOX-S + ground-plane BEV fusion, world-frame tracking, and advisory sidecar alerts ',
    'over the 2.0 s approach (`[-2.0 s, 0.0 s]` at 10 Hz, 21 sweeps/case) on all 12 `E/conflict` validation scenes.',
    '',
    '## Pooled 360° Ring Detection & Tracking (`3–35 m`, 12 clips / 252 sweeps)',
    '',
    '| Layout | Ring Matched | Ring Recall | Med. Error | Conflict Actor Sweeps Hit | Cases w/ Conflict Hit | Window Sidecar Alerts (Non-Fwd Only) |',
    '|---|---:|---:|---:|---:|---:|---:|',
  ]
  for lid, label in [('center', 'Front center'), ('forward_three', 'Three forward'), ('forward_plus_rear', 'Forward + rear'), ('all_seven', 'All seven')]:
    p = report['pooled'][lid]
    err = '—' if p['median_loc_error_m'] is None else f"{p['median_loc_error_m']:.2f} m"
    lines.append(
      f"| {label} | {p['matched_observations']} / {p['gt_observations']} | {100 * p['recall']:.1f}% | {err} | "
      f"{p['conflict_sweeps_matched']} / {p['conflict_sweeps_present']} | {p['conflict_cases_detected']} / 12 | "
      f"{p['window_alerts_total']} ({p['window_non_forward_alerts']}) |"
    )

  lines += [
    '',
    '## Per-Case Conflict Actor Lead Time & `t = 0` Sidecar Alerts',
    '',
    '| Case | Scarab / Springbok | Conflict Actor (`t=0` range, brg) | First Hit `center` | First Hit `fwd3` | First Hit `all7` | Lead-Time Gain (`all7` vs `fwd3` / `center`) | `all7` Roles Seeing Actor | `t=0` Sidecar Alerts (`all7` vs Scarab) |',
    '|---|---|---|---|---|---|---:|---|---|',
  ]
  for c in report['cases']:
    sc_s = ('Pass' if c['scarab_pass'] else 'Miss') + ' / ' + ('Pass' if c['springbok_pass'] else 'Miss')
    act_str = ', '.join(
      f"{a['category'].lower()} ({a['range_t0_m']}m, {a['bearing_t0_deg']:+.0f}°)" if a['range_t0_m'] is not None else a['category'].lower()
      for a in c['conflict_actors']
    )
    t_c = c['layouts']['center']['conflict_first_rel_s']
    t_f3 = c['layouts']['forward_three']['conflict_first_rel_s']
    t_a7 = c['layouts']['all_seven']['conflict_first_rel_s']
    fmt_t = lambda v: '—' if v is None else f'{v:+.1f} s'
    gain_f3 = 'NEW' if (t_a7 is not None and t_f3 is None) else (f'{t_f3 - t_a7:+.1f} s' if (t_a7 is not None and t_f3 is not None) else '—')
    gain_c = 'NEW' if (t_a7 is not None and t_c is None) else (f'{t_c - t_a7:+.1f} s' if (t_a7 is not None and t_c is not None) else '—')
    roles = ', '.join(c['layouts']['all_seven']['conflict_roles']) or '—'
    als = sorted({a['kind'] + ('*' if a['non_forward_only'] else '') for a in c['layouts']['all_seven']['t0_scarab_alerts']})
    lines.append(
      f"| `{c['case']}` | {sc_s} | {act_str} | {fmt_t(t_c)} | {fmt_t(t_f3)} | {fmt_t(t_a7)} | {gain_f3} / {gain_c} | {roles} | {', '.join(als) or 'Clear'} |"
    )
  lines.append('')
  lines.append('*`*` marks alerts sourced exclusively from side or rear cameras (non-forward only).*')
  lines.append('')
  return '\n'.join(lines)


def main():
  cv2.setNumThreads(1)
  t0 = time.time()
  sel_e = json.loads((ADV / 'study/selection.json').read_text())
  idx_e = json.loads((ADV / 'study/task/sealed/index.json').read_text())
  trajs_e = {t['case']: t for t in json.loads((ADV / 'study/results/trajectories.json').read_text())}
  conflicts = [(k, v['record'], int(idx_e[k]['stamp'])) for k, v in sorted(sel_e.items()) if v['group'] == 'conflict']
  assert len(conflicts) == 12

  sess = _http_session()
  net = Detector(WEIGHTS, threads=6)
  WORK.mkdir(parents=True, exist_ok=True)
  OUT.mkdir(parents=True, exist_ok=True)

  case_reports = []
  for k, rec, stamp in conflicts:
    t1 = time.time()
    frame_index, rig_path = prepare_conflict_case(sess, k, rec, stamp)
    boxes = run_detections(k, RAW / rec, rig_path, frame_index, net)
    rep = evaluate_case(k, rec, stamp, rig_path, boxes, trajs_e[k])
    case_reports.append(rep)
    a7 = rep['layouts']['all_seven']
    f3 = rep['layouts']['forward_three']
    print(
      f"{k}: done in {time.time() - t1:.1f}s | ring recall f3={100*f3['recall']:.1f}% -> a7={100*a7['recall']:.1f}% | "
      f"conflict hit f3={f3['conflict_first_rel_s']} a7={a7['conflict_first_rel_s']} roles={a7['conflict_roles']}",
      flush=True,
    )

  # Pool metrics across all 12 cases.
  pooled = {}
  for lid in LAYOUTS:
    gt = sum(c['layouts'][lid]['gt_observations'] for c in case_reports)
    mt = sum(c['layouts'][lid]['matched_observations'] for c in case_reports)
    cp = sum(c['layouts'][lid]['conflict_sweeps_present'] for c in case_reports)
    cm = sum(c['layouts'][lid]['conflict_sweeps_matched'] for c in case_reports)
    cd = sum(c['layouts'][lid]['conflict_sweeps_matched'] > 0 for c in case_reports)
    wa = sum(sum(c['layouts'][lid]['window_alert_counts'].values()) for c in case_reports)
    wnf = sum(c['layouts'][lid]['window_non_forward_alerts'] for c in case_reports)
    errs = [c['layouts'][lid]['median_loc_error_m'] for c in case_reports if c['layouts'][lid]['median_loc_error_m'] is not None]
    pooled[lid] = {
      'gt_observations': gt,
      'matched_observations': mt,
      'recall': round(mt / max(gt, 1), 4),
      'median_loc_error_m': round(float(np.median(errs)), 3) if errs else None,
      'conflict_sweeps_present': cp,
      'conflict_sweeps_matched': cm,
      'conflict_cases_detected': cd,
      'window_alerts_total': wa,
      'window_non_forward_alerts': wnf,
    }

  report = {
    'cases_count': len(case_reports),
    'pooled': pooled,
    'cases': case_reports,
    'note': 'Advisory offline 7-camera BEV sidecar on 12 E/conflict AV2 scenes ([-2.0 s, 0.0 s] at 10 Hz). No vehicle control.',
  }
  (OUT / 'conflict-bev-report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
  (OUT / 'conflict-bev-report.md').write_text(render_markdown(report))
  print(f'Wrote {OUT / "conflict-bev-report.json"} and .md in {time.time() - t0:.1f}s', flush=True)


if __name__ == '__main__':
  main()
