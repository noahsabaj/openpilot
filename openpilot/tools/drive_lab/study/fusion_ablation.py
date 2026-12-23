"""Zero-test-tuning ablation fusing frozen-Scarab probe (#1) with blind structured VLM intent (#2).

Tests whether combining Scarab's high-precision 20 Hz moving-approach probe with the VLM's
high-recall semantic cues (STOP / YIELD / red_light / stop_sign) preserves E/stop, S/stop,
S/red_light, and E/conflict gains while eliminating C/fixed, E/control, and E/depart false stops.

All gating rules are fixed a priori (zero tuning on C, E, or S). Never modifies sealed receipts.
"""

from __future__ import annotations

import json

import numpy as np

from openpilot.tools.trajectory_lab.compare import xy

from study import suite
from study.probe_train import (
  PROBE_DIR,
  Standardizer,
  build_feature_views,
  fit_decel,
  fit_stop,
  moving_rows,
  stop_labels,
  stratified_split,
)
from study.structured_intent_eval import brake_along_polyline, load_intent_csv, structured_hybrid

MODES = {'VLM Moving-Only': 'vlm_moving_only', 'Probe + VLM Agree': 'probe_vlm_agree', 'Probe + VLM Soft': 'probe_vlm_soft'}


def fit_probe_predictions():
  """Re-fit the exact probe_dev-selected Linear(hidden+parsed) & Moving Linear(hidden+parsed) strictly on disjoint train."""
  tr_meta = json.loads((PROBE_DIR / 'train_meta.json').read_text())
  te_meta = json.loads((PROBE_DIR / 'test_meta.json').read_text())
  tr_z = np.load(PROBE_DIR / 'train_features.npz')
  te_z = np.load(PROBE_DIR / 'test_features.npz')
  probe_rep = json.loads((suite.OUT / 'probe-report.json').read_text())

  regimes = [c['regime'] for c in tr_meta['clips']]
  tr_idx, _ = stratified_split(regimes, dev_frac=0.2, seed=20261219)
  y_stop = stop_labels(tr_meta['clips'])
  y_dec = tr_z['opt_decel'].astype(np.float64)
  X_tr_all = build_feature_views(tr_z)['hidden_parsed']
  X_te_all = build_feature_views(te_z)['hidden_parsed']

  out = {}
  for name, idx_fit in [('Linear(hidden+parsed)', tr_idx), ('Moving Linear(hidden+parsed)', moving_rows(tr_idx, regimes))]:
    cfg = probe_rep['probes'][name]
    std = Standardizer().fit(X_tr_all[idx_fit])
    X_fit, X_te = std.transform(X_tr_all[idx_fit]), std.transform(X_te_all)
    p_te = fit_stop(X_fit, y_stop[idx_fit], cfg['cls_reg'])(X_te)
    a_te = fit_decel(X_fit, y_dec[idx_fit], cfg['reg_l2'])(X_te)
    out[name] = {c['case']: {'p_stop': float(p_te[i]), 'a_hat': float(a_te[i])} for i, c in enumerate(te_meta['cases'])}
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

  # 2. Strict agreement: move-only (v0 >= 2.0) AND both VLM (STOP) and Scarab probe agree (p_mov >= 0.35 or p_all >= 0.45),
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
  for code, groups in rep['studies'].items():
    lines += [f'## Set `{code}`', '', *suite.tables(code, groups)]
  return lines


def main():
  probes = fit_probe_predictions()
  moving, pooled = (probes[name] for name in ('Moving Linear(hidden+parsed)', 'Linear(hidden+parsed)'))
  studies = {}
  for code, groups in suite.GROUPS.items():
    trajs, actors = suite.cases(code)
    intents = load_intent_csv(suite.OUT / code / 'gemini-intent.csv', [t['case'] for t in trajs])

    def predict(t, intents=intents):
      base, k = suite.forecasts(t), t['case']
      return base | {f'{b} + {label}': fuse_probe_vlm(base[b], intents[k], moving[k], pooled[k], mode=mode) for b in base for label, mode in MODES.items()}

    studies[code] = suite.score(trajs, actors, predict, groups)
  report = {'total_cases': 125, 'studies': studies}
  suite.write('fusion-ablation-report', report, render_markdown(report))


if __name__ == '__main__':
  main()
