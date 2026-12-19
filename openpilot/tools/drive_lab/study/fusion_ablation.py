"""Zero-test-tuning ablation fusing frozen-Scarab probe (#1) with blind structured VLM intent (#2).

Tests whether combining Scarab's high-precision 20 Hz moving-approach probe with the VLM's
high-recall semantic cues (STOP / YIELD / red_light / stop_sign) preserves E/stop, S/stop,
S/red_light, and E/conflict gains while eliminating C/fixed, E/control, and E/depart false stops.

All gating rules are fixed a priori (zero tuning on C, E, or S). Never modifies sealed receipts.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

ADV = Path(__file__).resolve().parents[1]
if str(ADV) not in sys.path:
  sys.path.insert(0, str(ADV))

from openpilot.tools.trajectory_lab.challenge import signal_tests
from openpilot.tools.trajectory_lab.compare import HORIZONS, metrics, summarize, xy
from openpilot.tools.trajectory_lab.events import Scene

from study.probe_train import (
  Standardizer,
  build_feature_views,
  fit_logistic,
  fit_ridge,
  sigmoid,
  stratified_split,
)
from study.structured_intent_eval import brake_along_polyline, load_intent_csv, structured_hybrid

PROBE_DIR = ADV / 'study/probe'
OUT = ADV / '../../outputs/Drive-Lab/results'


def fit_probe_predictions():
  """Re-fit the exact probe_dev-selected Linear(hidden+parsed) & Moving Linear(hidden+parsed) strictly on disjoint train."""
  tr_meta = json.loads((PROBE_DIR / 'train_meta.json').read_text())
  te_meta = json.loads((PROBE_DIR / 'test_meta.json').read_text())
  tr_z = np.load(PROBE_DIR / 'train_features.npz')
  te_z = np.load(PROBE_DIR / 'test_features.npz')
  probe_rep = json.loads((OUT / 'probe-report.json').read_text())

  regimes = [c['regime'] for c in tr_meta['clips']]
  tr_idx, _ = stratified_split(regimes, dev_frac=0.2, seed=20261219)
  mov_mask = np.array([r in ('stop', 'slowdown', 'cruise') for r in regimes])
  tr_mov = np.array([i for i in tr_idx if mov_mask[i]])

  y_stop = np.array([1.0 if c['obs_last_step'] <= 1.0 else 0.0 for c in tr_meta['clips']], dtype=np.float64)
  y_dec = tr_z['opt_decel'].astype(np.float64)
  X_tr_all = build_feature_views(tr_z)['hidden_parsed']
  X_te_all = build_feature_views(te_z)['hidden_parsed']

  out = {}
  for name, idx_fit in [('Linear(hidden+parsed)', tr_idx), ('Moving Linear(hidden+parsed)', tr_mov)]:
    cfg = probe_rep['probes'][name]
    std = Standardizer().fit(X_tr_all[idx_fit])
    w_c, b_c = fit_logistic(std.transform(X_tr_all[idx_fit]), y_stop[idx_fit], cfg['cls_reg'])
    w_r, b_r = fit_ridge(std.transform(X_tr_all[idx_fit]), y_dec[idx_fit], cfg['reg_l2'])
    p_te = sigmoid(std.transform(X_te_all) @ w_c + b_c)
    a_te = np.clip(std.transform(X_te_all) @ w_r + b_r, 0.0, 3.5)
    out[name] = {
      'tau': cfg['dev_policy']['tau'],
      'by_case': {
        c['case']: {'p_stop': float(p_te[i]), 'a_hat': float(a_te[i])}
        for i, c in enumerate(te_meta['cases'])
      },
    }
  return out


def fuse_probe_vlm(base_xy, intent_row, probe_mov, probe_all, *, mode):
  """A priori fusion strategies (zero test-set tuning)."""
  p = xy(base_xy)
  v0 = float(np.linalg.norm(p[0]))
  intent = intent_row['intent']
  conf = intent_row['confidence']
  dist = intent_row['stop_distance_m']
  decel = intent_row['decel_mps2']
  cue = intent_row['cue']
  p_mov = probe_mov['p_stop']
  a_mov = probe_mov['a_hat']
  p_all = probe_all['p_stop']

  # 1. Moving-only guard on structured VLM (never override departures from rest v0 < 2.0 m/s).
  if mode == 'vlm_moving_only':
    if v0 < 2.0:
      return p.copy()
    return structured_hybrid(p, intent_row, mode='stop_yield_dist')

  # 2. Strict agreement: move-only (v0 >= 2.0) AND both VLM (STOP) and Scarab probe agree (p_mov >= 0.30 or p_all >= 0.40),
  #    OR VLM sees an explicit red/yellow traffic light at high confidence (>= 0.90) where Scarab's vision may lack signal color.
  if mode == 'probe_vlm_agree':
    if v0 < 2.0:
      return p.copy()
    is_signal_cue = any(tok in cue for tok in ('red_light', 'yellow_light', 'red_left', 'ped_crossing'))
    if intent == 'STOP' and conf >= 0.60:
      if p_mov >= 0.35 or p_all >= 0.45 or (is_signal_cue and conf >= 0.90):
        # Smooth distance/probe-blended deceleration.
        a_vlm = decel if decel >= 0.5 else 1.5
        a_kin = (0.5 * v0 * v0 / dist) if (dist >= 3.0) else a_vlm
        a_use = float(np.clip(0.5 * a_vlm + 0.5 * min(a_kin, 2.5), 1.1, 2.2))
        return brake_along_polyline(p, a_use, min_speed_mps=0.0)
    if intent == 'YIELD' and conf >= 0.70 and p_mov >= 0.20:
      a_y = float(np.clip(decel if decel >= 0.5 else 1.1, 0.7, 1.5))
      return brake_along_polyline(p, a_y, min_speed_mps=max(1.5, 0.5 * v0))
    return p.copy()

  # 3. Continuous reliability-weighted blend (moving-only): combine probe continuous braking with VLM STOP/YIELD signal.
  if mode == 'probe_vlm_soft':
    if v0 < 2.0:
      return p.copy()
    # Probe-only strong stop still fires if VLM says STOP or YIELD (never overrides clean CRUISE at high conf >= 0.92).
    if intent == 'CRUISE' and conf >= 0.92:
      return p.copy()
    if intent == 'STOP' and conf >= 0.65:
      # Require mild corroboration unless explicit traffic light cue.
      is_sig = any(tok in cue for tok in ('red_light', 'yellow_light', 'red_left'))
      if p_mov >= 0.25 or is_sig or (dist > 0 and dist <= 16.0 and conf >= 0.92):
        a_use = float(np.clip(max(a_mov, 1.45), 1.2, 2.0))
        return brake_along_polyline(p, a_use, min_speed_mps=0.0)
    if intent == 'YIELD' and conf >= 0.75:
      a_y = float(np.clip(decel if decel >= 0.5 else 1.1, 0.7, 1.4))
      return brake_along_polyline(p, a_y, min_speed_mps=max(1.8, 0.5 * v0))
    # Fallback: very high probe stop probability when VLM is uncertain.
    if p_mov >= 0.65 and p_all >= 0.65:
      return brake_along_polyline(p, float(np.clip(a_mov, 1.0, 2.0)), min_speed_mps=0.0)
    return p.copy()

  raise ValueError(mode)


def _eval_row(path, truth, actors=None):
  row = metrics(path, truth)
  last = float(np.linalg.norm(path[4] - path[3]))
  err = float(np.linalg.norm(path[4] - truth[4]))
  row['predicted_still'] = bool(last <= 1.0)
  row['stop'] = bool(last <= 1.0 and err <= 5.0)
  if actors is not None:
    row.update(signal_tests(path, truth, actors))
  return row


def _summarize_group(rows, has_actors):
  s = summarize(rows)
  s['predicted_still'] = sum(r['predicted_still'] for r in rows)
  s['stop'] = sum(r['stop'] for r in rows)
  if has_actors:
    for k in ('stop_3m', 'stop_7m', 'depart', 'clear', 'progress', 'clear_and_progress'):
      s[k] = sum(r[k] for r in rows)
  dx = [float(r['end_dx_m']) for r in rows]
  s['median_end_dx_m'] = round(float(np.median(dx)), 3)
  return s


def render_markdown(rep):
  lines = [
    '# Probe + Structured VLM Agreement Fusion Ablation (125 Cases)',
    '',
    'Tests principled, a priori fusion strategies combining **frozen-Scarab’s 20 Hz probe (#1)** with ',
    '**blind structured VLM intent (#2)** across all 125 frozen cases (`C` 32, `E` 61, `S` 32) — zero tuning on test sets.',
    '',
    '- **`VLM Moving-Only`**: skips VLM override when `v0 < 2.0 m/s` (protects departures from rest).',
    '- **`Probe + VLM Agree`**: moving-only (`v0 >= 2.0 m/s`) AND requires Scarab probe corroboration (`p_mov >= 0.35` or `p_all >= 0.45`) or high-confidence signal/crossing cue (`>= 0.90`).',
    '- **`Probe + VLM Soft`**: moving-only soft reliability blend (high-confidence `CRUISE` suppresses false probe brakes; corroboration or signal cues enable calibrated braking; `YIELD` slows while keeping progress).',
    '',
  ]
  for code in ('C', 'E', 'S'):
    lines.append(f'## Set `{code}`')
    lines.append('')
    for g, models in rep['studies'][code].items():
      first = next(iter(models.values()))
      has_extra = 'clear_and_progress' in first
      lines.append(f"### `{code}/{g}` (`n={first['n']}`)")
      lines.append('')
      if has_extra:
        lines.append('| Model | ADE | 1 s err | 5 s err | `still` | `stop` (≤5 m) | `depart` | `clear+prog` | med dx |')
        lines.append('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
      else:
        lines.append('| Model | ADE | 1 s err | 5 s err | `still` | `stop` (≤5 m) | med dx |')
        lines.append('|---|---:|---:|---:|---:|---:|---:|')
      for mname, v in models.items():
        if has_extra:
          lines.append(
            f"| {mname} | {v['ade_m']:.2f} m | {v['one_second_m']:.2f} m | {v['endpoint_m']:.2f} m | "
            f"{v['predicted_still']}/{v['n']} | {v['stop']}/{v['n']} | {v['depart']}/{v['n']} | "
            f"{v['clear_and_progress']}/{v['n']} | {v['median_end_dx_m']:+.2f} m |"
          )
        else:
          lines.append(
            f"| {mname} | {v['ade_m']:.2f} m | {v['one_second_m']:.2f} m | {v['endpoint_m']:.2f} m | "
            f"{v['predicted_still']}/{v['n']} | {v['stop']}/{v['n']} | {v['median_end_dx_m']:+.2f} m |"
          )
      lines.append('')
  return '\n'.join(lines)


def main():
  probes = fit_probe_predictions()
  p_mov_map = probes['Moving Linear(hidden+parsed)']['by_case']
  p_all_map = probes['Linear(hidden+parsed)']['by_case']

  specs = [
    ('C', ADV / 'bench/results/trajectories.json', OUT / 'C/gemini-intent.csv', None, None, None, ('fixed', 'enriched')),
    (
      'E',
      ADV / 'study/results/trajectories.json',
      OUT / 'E/gemini-intent.csv',
      ADV / 'study/selection.json',
      ADV / 'study/task/sealed/index.json',
      ADV / 'study/raw',
      ('stop', 'stopped_car', 'red_light', 'depart', 'green_light', 'conflict', 'control'),
    ),
    (
      'S',
      ADV / 'study/signals/results/trajectories.json',
      OUT / 'S/gemini-intent.csv',
      ADV / 'study/signals/selection.json',
      ADV / 'study/signals/task/sealed/index.json',
      ADV / 'study/raw',
      ('stop', 'red_light', 'move', 'green_approach'),
    ),
  ]

  studies = {}
  modes = [
    ('VLM Moving-Only', 'vlm_moving_only'),
    ('Probe + VLM Agree', 'probe_vlm_agree'),
    ('Probe + VLM Soft', 'probe_vlm_soft'),
  ]

  for code, traj_p, csv_p, sel_p, idx_p, raw_dir, groups in specs:
    trajs = json.loads(traj_p.read_text())
    intents = load_intent_csv(csv_p, [t['case'] for t in trajs])
    has_actors = sel_p is not None
    scenes = {}
    if has_actors:
      roles = json.loads(sel_p.read_text())
      index = json.loads(idx_p.read_text())
      for t in trajs:
        k = t['case']
        sc = Scene((raw_dir / roles[k]['record']).resolve())
        scenes[k] = sc.actors(sc.seconds(index[k]['stamp']))

    model_names = ['Scarab', 'Springbok'] + [f'{b} + {ml}' for b in ('Scarab', 'Springbok') for ml, _ in modes]
    rows = []
    for t in trajs:
      k = t['case']
      truth = xy(t['observed'])
      actors = scenes.get(k)
      preds = {'Scarab': xy(t['forecasts']['Scarab']), 'Springbok': xy(t['forecasts']['Springbok'])}
      for b in ('Scarab', 'Springbok'):
        for ml, mkey in modes:
          preds[f'{b} + {ml}'] = fuse_probe_vlm(preds[b], intents[k], p_mov_map[k], p_all_map[k], mode=mkey)
      for mname, path in preds.items():
        st = _eval_row(path, truth, actors=actors)
        st['end_dx_m'] = float(path[4, 0] - truth[4, 0])
        rows.append({'case': k, 'panel': t['panel'], 'subtype': t.get('subtype', ''), 'model': mname, **st})

    studies[code] = {}
    for g in groups:
      g_rows = [r for r in rows if g in (r['panel'], r['subtype'])]
      if not g_rows:
        continue
      studies[code][g] = {m: _summarize_group([r for r in g_rows if r['model'] == m], has_actors) for m in model_names}

  report = {'total_cases': 125, 'studies': studies}
  (OUT / 'fusion-ablation-report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
  (OUT / 'fusion-ablation-report.md').write_text(render_markdown(report))
  print(f'Wrote {OUT / "fusion-ablation-report.json"} and .md', flush=True)


if __name__ == '__main__':
  main()
