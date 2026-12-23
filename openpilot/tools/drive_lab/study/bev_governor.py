"""Zero-VLM kinematic 360-degree BEV Corridor-TTC Yield Governor on E/conflict (12) + E/control (8).

Reuses cached 7-camera YOLOX-S boxes for E/conflict (`study/conflict_rings/E##/`) and fetches the
same 7-camera 10 Hz [-2.0 s, 0.0 s] approach windows for all 8 E/control scenes as a false-positive
safety benchmark. Evaluates purely kinematic BEV-guided yield braking (no learned weights, no VLM)
under `center`, `forward_three`, and `all_seven` camera layouts for both Scarab and Springbok.

Advisory offline research only; never modifies sealed study receipts or outputs.
"""

from __future__ import annotations

import json
import time

import cv2
import numpy as np

from openpilot.tools.surround_lab.av2_score import LAYOUTS, sweeps as load_sweeps
from openpilot.tools.surround_lab.bev import FORWARD_ROLES
from openpilot.tools.surround_lab.detector import Detector
from openpilot.tools.surround_lab.rig import load_rig
from openpilot.tools.surround_lab.scoring import iter_tracks
from openpilot.tools.trajectory_lab.compare import xy
from openpilot.tools.trajectory_lab.events import Scene

from study import suite
from study.conflict_bev import (
  METHOD,
  OUT,
  RAW,
  WEIGHTS,
  WORK,
  _http_session,
  _plan_to_ego_flu,
  prepare_conflict_case,
  run_detections,
)
from study.structured_intent_eval import brake_along_polyline


PASSES = ('clear', 'progress', 'clear_and_progress', 'depart')
NOTE = METHOD + (
  ' A weak track no longer hides a later well-confirmed one. Superseded `E/conflict` clear+progress: Scarab 9, and 10 with every Yield '
  'layout; Springbok 10, and 11 with every Yield layout. Superseded `E/control` ADE with all seven cameras and Yield: Scarab 4.89 m, '
  'Springbok 3.40 m.'
)


def _sample_polyline_flu(plan_flu, t_grid):
  """Piecewise-linear interpolation of 5-second FLU plan at arbitrary times t_grid in [0, 5]."""
  pts = np.vstack(([0.0, 0.0], plan_flu))
  ts = np.arange(6, dtype=float)
  return np.column_stack([np.interp(t_grid, ts, pts[:, 0]), np.interp(t_grid, ts, pts[:, 1])])


def bev_corridor_ttc(tracks, plan_flu, *, corridor_half_width_m=1.05, max_horizon_s=4.5):
  """Compute earliest physical forward-corridor conflict from confirmed BEV tracks.

  Guards against three monocular flat-ground failure modes:
    1. Strictly ahead of front bumper (tr.x > 1.5 m) so rear-following vehicles never trigger braking.
    2. True lane corridor half-width (~1.05 m + actor half-width) so sidewalk pedestrians are not grabbed.
    3. Ignores tracks with |y| > 4.5 m and fewer than 6 hits, and extrapolates velocity only from 5 hits.
  """
  t_grid = np.arange(0.2, max_horizon_s + 1e-6, 0.2)
  ego_pts = _sample_polyline_flu(plan_flu, t_grid)
  risks = []
  for tr in tracks:
    if not tr.confirmed or tr.x <= 1.5:
      continue
    # Ignore distant multi-lane tracks whose flat-ground depth jitter creates spurious lateral velocity.
    if abs(tr.y) > 4.5 and tr.hits < 6:
      continue
    pad = 0.70 if tr.tag == 'vehicle' else 0.45
    thresh = corridor_half_width_m + pad

    # Propagate velocity only for well-established tracks (hits >= 5); otherwise test static obstacle only.
    scales = (0.0,)
    vx = vy = 0.0
    if tr.hits >= 5:
      vx = float(np.clip(tr.vx * 0.7, -15.0, 15.0))
      vy = float(np.clip(tr.vy * 0.5, -5.0, 5.0))
      # Only extrapolate laterally if track is moving inward toward the ego lane.
      if tr.y * vy > 0:
        vy = 0.0
      scales = (1.0, 0.0) if np.hypot(tr.vx, tr.vy) < 3.0 else (1.0,)

    best_ttc = None
    best_d = 1e9
    for scale in scales:
      tr_x = tr.x + scale * vx * t_grid
      tr_y = tr.y + scale * vy * t_grid
      dists = np.hypot(ego_pts[:, 0] - tr_x, ego_pts[:, 1] - tr_y)
      valid = (tr_x > 1.5) & (dists <= thresh)
      if valid.any():
        j = int(np.flatnonzero(valid)[0])
        ttc = float(t_grid[j])
        if best_ttc is None or ttc < best_ttc:
          best_ttc = ttc
          best_d = float(dists[j])

    if best_ttc is not None:
      risks.append(
        {
          'track_id': tr.track_id,
          'tag': tr.tag,
          'ttc_s': round(best_ttc, 2),
          'clearance_m': round(best_d, 2),
          'x_m': round(tr.x, 2),
          'y_m': round(tr.y, 2),
          'vx_mps': round(tr.vx, 2),
          'vy_mps': round(tr.vy, 2),
          'hits': tr.hits,
          'roles': [r.name for r in tr.roles],
          'non_forward_only': all(r not in FORWARD_ROLES for r in tr.roles),
        }
      )
  risks.sort(key=lambda r: (r['ttc_s'], r['clearance_m']))
  return risks


def apply_bev_governor(base_xy, tracks, *, mode='ttc_yield'):
  """Apply purely kinematic BEV yield braking when a confirmed forward track threatens the planned corridor.

  Returns the path and the risk it brakes for, or None if the path is unchanged.
  """
  p = xy(base_xy)
  v0 = float(np.linalg.norm(p[0]))
  if v0 < 1.5:
    return p.copy(), None
  # Require well-confirmed track (hits >= 4) before intervening in open-loop trajectory.
  top = next((r for r in bev_corridor_ttc(tracks, _plan_to_ego_flu(p)) if r['hits'] >= 4), None)
  if top is None:
    return p.copy(), None
  ttc = top['ttc_s']

  if mode == 'ttc_yield':
    # Purely kinematic gentle yield: slow smoothly to let conflict clear while preserving progress.
    a_yield = float(np.clip(1.8 / max(ttc, 1.0), 0.6, 1.5))
    v_floor = max(2.0, 0.55 * v0)
    return brake_along_polyline(p, a_yield, min_speed_mps=v_floor), top

  if mode == 'ttc_brake_harder':
    # Stronger kinematic braking (allows full stop if obstacle is stopped directly in-lane ahead).
    is_ahead_stopped = abs(top['y_m']) <= 1.6 and top['vx_mps'] < 1.5
    if is_ahead_stopped and top['x_m'] <= max(22.0, 2.5 * v0):
      stop_d = max(3.5, top['x_m'] - 5.0)
      a_req = float(np.clip(0.5 * v0 * v0 / stop_d, 1.0, 2.4))
      return brake_along_polyline(p, a_req, min_speed_mps=0.0), top
    a_req = float(np.clip(2.6 / max(ttc, 0.9), 0.9, 2.2))
    v_floor = max(1.2, 0.35 * v0)
    return brake_along_polyline(p, a_req, min_speed_mps=v_floor), top

  raise ValueError(mode)


def render_markdown(rep):
  lines = [
    '# Zero-VLM 360° BEV Corridor-TTC Yield Governor (`E/conflict` + `E/control`)',
    '',
    'Tests a purely kinematic, zero-VLM yield governor driven solely by `bev.py` confirmed tracks over ',
    '`[-2.0 s, 0.0 s]` (10 Hz) on **all 12 `E/conflict`** scenes and **all 8 `E/control`** false-positive safety scenes.',
    '',
    NOTE,
    '',
  ]
  for group in ('conflict', 'control'):
    g = rep['groups'][group]
    first = next(iter(g.values()))
    lines.append(f"## `E/{group}` (`n={first['n']}`)")
    lines.append('')
    lines.append('| Model | ADE | 1 s err | 5 s err | `clear` | `progress` | `clear+prog` | `still` | med dx |')
    lines.append('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for mname, v in g.items():
      lines.append(
        f"| {mname} | {v['ade_m']:.2f} m | {v['one_second_m']:.2f} m | {v['endpoint_m']:.2f} m | "
        f"{v['clear']}/{v['n']} | {v['progress']}/{v['n']} | {v['clear_and_progress']}/{v['n']} | "
        f"{v['predicted_still']}/{v['n']} | {v['median_end_dx_m']:+.2f} m |"
      )
    lines.append('')

  lines += [
    '## Per-Case Governor Triggers (`all_seven`, `ttc_yield` vs Scarab)',
    '',
    '| Case | Group | Scarab Base (`clear+prog`) | Scarab + BEV Yield (`clear+prog`) | BEV Risk Braked For (`tag`, `TTC`, `x, y`) |',
    '|---|---|---|---|---|',
  ]
  for row in rep['per_case']:
    top = row['top_risk_scarab_all7']
    rstr = (
      f"{top['tag']} TTC={top['ttc_s']:.1f}s @ ({top['x_m']:.1f}, {top['y_m']:+.1f})m hits={top['hits']}"
      if top
      else 'None (passthrough)'
    )
    b_s = 'Pass' if row['scarab_base_cp'] else 'Miss'
    g_s = 'Pass' if row['scarab_gov_all7_cp'] else 'Miss'
    lines.append(f"| `{row['case']}` | `{row['group']}` | {b_s} | {g_s} | {rstr} |")
  lines.append('')
  return lines


def main():
  cv2.setNumThreads(1)
  t0 = time.time()
  sel_e = json.loads((suite.ADV / 'study/selection.json').read_text())
  idx_e = json.loads((suite.ADV / 'study/task/sealed/index.json').read_text())
  trajs_e = {t['case']: t for t in json.loads((suite.ADV / 'study/results/trajectories.json').read_text())}
  targets = [(k, v['group'], v['record'], int(idx_e[k]['stamp'])) for k, v in sorted(sel_e.items()) if v['group'] in ('conflict', 'control')]
  assert len(targets) == 20, f'expected 12 conflict + 8 control, got {len(targets)}'

  sess = _http_session()
  net = Detector(WEIGHTS, threads=6)
  WORK.mkdir(parents=True, exist_ok=True)
  OUT.mkdir(parents=True, exist_ok=True)

  prepared = {}
  for k, grp, rec, stamp in targets:
    t1 = time.time()
    fidx, rig_p = prepare_conflict_case(sess, k, rec, stamp)
    boxes = run_detections(k, RAW / rec, rig_p, fidx, net)
    sc = Scene(RAW / rec)
    actors = sc.actors(sc.seconds(stamp))
    prepared[k] = (grp, rec, rig_p, boxes, actors, trajs_e[k])
    print(f'{k} ({grp:8s}): ready in {time.time() - t1:.1f}s', flush=True)

  rows = []
  per_case = []
  eval_layouts = ('center', 'forward_three', 'all_seven')

  for k, grp, rec, stamp in targets:
    _, _, rig_p, boxes, actors, trow = prepared[k]
    truth = xy(trow['observed'])
    sc_base = xy(trow['forecasts']['Scarab'])
    sp_base = xy(trow['forecasts']['Springbok'])

    cameras = load_rig(rig_p)
    poses, _ = load_sweeps(RAW / rec)
    tracks_by_layout = {}
    for lid in eval_layouts:
      *_, (_, _, tracks_by_layout[lid], _) = iter_tracks(cameras, poses, boxes['frames'], LAYOUTS[lid], stamp)

    preds = {'Scarab': sc_base, 'Springbok': sp_base}
    braked_for = None
    for bname, bxy in (('Scarab', sc_base), ('Springbok', sp_base)):
      for lid in eval_layouts:
        for mode, mlabel in (('ttc_yield', 'BEV Yield'), ('ttc_brake_harder', 'BEV Brake')):
          if lid != 'all_seven' and mode == 'ttc_brake_harder':
            continue
          p_out, risk = apply_bev_governor(bxy, tracks_by_layout[lid], mode=mode)
          preds[f'{bname} + {mlabel} ({lid})'] = p_out
          if bname == 'Scarab' and lid == 'all_seven' and mode == 'ttc_yield':
            braked_for = risk

    evals = {m: suite.score_path(p, truth, actors) for m, p in preds.items()}
    for m, ev in evals.items():
      rows.append({'case': k, 'group': grp, 'model': m, **ev})
    per_case.append(
      {
        'case': k,
        'group': grp,
        'scarab_base_cp': bool(evals['Scarab']['clear_and_progress']),
        'scarab_gov_all7_cp': bool(evals['Scarab + BEV Yield (all_seven)']['clear_and_progress']),
        'springbok_base_cp': bool(evals['Springbok']['clear_and_progress']),
        'springbok_gov_all7_cp': bool(evals['Springbok + BEV Yield (all_seven)']['clear_and_progress']),
        'top_risk_scarab_all7': braked_for,
      }
    )

  model_order = [
    'Scarab',
    'Scarab + BEV Yield (center)',
    'Scarab + BEV Yield (forward_three)',
    'Scarab + BEV Yield (all_seven)',
    'Scarab + BEV Brake (all_seven)',
    'Springbok',
    'Springbok + BEV Yield (center)',
    'Springbok + BEV Yield (forward_three)',
    'Springbok + BEV Yield (all_seven)',
    'Springbok + BEV Brake (all_seven)',
  ]
  groups_out = {}
  for grp in ('conflict', 'control'):
    groups_out[grp] = {m: suite.summarize_group([r for r in rows if r['group'] == grp and r['model'] == m], PASSES) for m in model_order}

  report = {
    'cases_count': len(targets),
    'groups': groups_out,
    'per_case': per_case,
    'note': NOTE,
    'elapsed_s': round(time.time() - t0, 2),
  }
  suite.write('bev-governor-report', report, render_markdown(report), OUT)


if __name__ == '__main__':
  main()
