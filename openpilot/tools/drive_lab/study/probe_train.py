"""Train and evaluate lightweight longitudinal stop/deceleration probes on frozen Scarab features.

Strict zero-leakage protocol:
  - Train and dev splits come solely from disjoint AV2 `train/` clips (`study/probe/train_features.npz`),
    partitioned 80/20 at the recording level (1 clip per recording).
  - Hyperparameters and gating thresholds are selected strictly on `probe_dev`.
  - Frozen test sets C (32), E (61), and S (32) are evaluated once at the end without tuning.
  - Pure NumPy + SciPy L-BFGS-B; passive offline analysis only.
"""

from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
from scipy.optimize import minimize

from openpilot.tools.trajectory_lab.challenge import signal_tests
from openpilot.tools.trajectory_lab.compare import HORIZONS, metrics, summarize, xy
from openpilot.tools.trajectory_lab.events import Scene

ADV = Path(__file__).resolve().parents[1]
PROBE_DIR = ADV / 'study/probe'
OUT = ADV / '../../outputs/Drive-Lab/results'


def apply_braking(base_xy, decel_mps2, *, hold_still=False, stop_dist_m=None):
  """Apply smooth longitudinal braking along base_xy polyline, preserving lateral geometry."""
  p = xy(base_xy)
  if hold_still:
    return np.zeros_like(p)
  if decel_mps2 <= 1e-6 and stop_dist_m is None:
    return p.copy()
  pts = np.vstack(([0.0, 0.0], p))
  segs = np.linalg.norm(np.diff(pts, axis=0), axis=1)
  s_base = np.r_[0.0, np.cumsum(segs)]
  v0 = float(segs[0])
  if v0 < 0.05:
    return p.copy()
  a = float(decel_mps2)
  if stop_dist_m is not None and stop_dist_m > 0.5:
    a_dist = 0.5 * v0 * v0 / float(stop_dist_m)
    a = max(a, a_dist) if a > 0 else a_dist
  a = float(np.clip(a, 0.4, 3.5))
  t_stop = v0 / a
  s_max = 0.5 * v0 * v0 / a
  out = np.empty_like(p)
  for i, t in enumerate(HORIZONS):
    s_brake = v0 * t - 0.5 * a * t * t if t <= t_stop else s_max
    s_hyb = min(float(s_base[i + 1]), float(s_brake))
    out[i, 0] = float(np.interp(s_hyb, s_base, pts[:, 0]))
    out[i, 1] = float(np.interp(s_hyb, s_base, pts[:, 1]))
  return out


def sigmoid(z):
  z = np.clip(z, -30.0, 30.0)
  return 1.0 / (1.0 + np.exp(-z))


def roc_auc(y_true, scores):
  y = np.asarray(y_true, dtype=int)
  s = np.asarray(scores, dtype=float)
  pos = y == 1
  neg = y == 0
  n_pos, n_neg = int(pos.sum()), int(neg.sum())
  if n_pos == 0 or n_neg == 0:
    return None
  order = np.argsort(s)
  ranks = np.empty_like(order, dtype=float)
  ranks[order] = np.arange(1, len(s) + 1, dtype=float)
  # Handle ties by averaging ranks.
  sorted_s = s[order]
  i = 0
  while i < len(sorted_s):
    j = i + 1
    while j < len(sorted_s) and sorted_s[j] == sorted_s[i]:
      j += 1
    if j > i + 1:
      ranks[order[i:j]] = 0.5 * (i + 1 + j)
    i = j
  auc = (ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
  return float(auc)


class Standardizer:
  def __init__(self):
    self.mean = None
    self.std = None

  def fit(self, X):
    self.mean = X.mean(axis=0)
    self.std = X.std(axis=0)
    self.std = np.where(self.std < 1e-6, 1.0, self.std)
    return self

  def transform(self, X):
    return (X - self.mean) / self.std


def fit_logistic(X, y, reg_l2, sample_weight=None):
  """L2-regularized binary logistic regression via L-BFGS-B."""
  n, d = X.shape
  w_s = np.ones(n, dtype=float) if sample_weight is None else np.asarray(sample_weight, dtype=float)
  w_s = w_s / w_s.mean()

  def loss_and_grad(params):
    w, b = params[:-1], params[-1]
    z = X @ w + b
    p = sigmoid(z)
    # Numerically stable log-loss
    ll = np.logaddexp(0.0, z) - y * z
    loss = float(np.mean(w_s * ll)) + 0.5 * reg_l2 * float(w @ w)
    diff = (w_s * (p - y)) / n
    gw = X.T @ diff + reg_l2 * w
    gb = float(diff.sum())
    return loss, np.r_[gw, gb]

  res = minimize(loss_and_grad, np.zeros(d + 1), jac=True, method='L-BFGS-B', options={'maxiter': 500})
  return res.x[:-1], float(res.x[-1])


def fit_ridge(X, y, reg_l2):
  """Closed-form L2-regularized Ridge regression (unpenalized intercept)."""
  n, d = X.shape
  xm = X.mean(axis=0)
  ym = float(y.mean())
  Xc = X - xm
  yc = y - ym
  if n < d:
    # Dual Woodbury form: w = Xc^T (Xc Xc^T + reg I)^-1 yc
    K = Xc @ Xc.T + reg_l2 * np.eye(n)
    alpha = np.linalg.solve(K, yc)
    w = Xc.T @ alpha
  else:
    A = Xc.T @ Xc + reg_l2 * np.eye(d)
    w = np.linalg.solve(A, Xc.T @ yc)
  b = ym - float(xm @ w)
  return w, b


def fit_mlp_binary(X, y, hidden_dim=24, reg_l2=0.1, seed=42):
  """Compact 1-hidden-layer tanh MLP with L2 weight decay trained by L-BFGS-B."""
  n, d = X.shape
  rng = np.random.default_rng(seed)
  scale1 = np.sqrt(1.0 / d)
  scale2 = np.sqrt(1.0 / hidden_dim)
  init = np.concatenate(
    [
      rng.normal(0.0, scale1, size=d * hidden_dim),
      np.zeros(hidden_dim),
      rng.normal(0.0, scale2, size=hidden_dim),
      np.zeros(1),
    ]
  )
  s1 = d * hidden_dim
  s2 = s1 + hidden_dim
  s3 = s2 + hidden_dim

  def unpack(params):
    W1 = params[:s1].reshape(d, hidden_dim)
    b1 = params[s1:s2]
    w2 = params[s2:s3]
    b2 = params[s3]
    return W1, b1, w2, b2

  def loss_and_grad(params):
    W1, b1, w2, b2 = unpack(params)
    a1 = X @ W1 + b1
    h = np.tanh(a1)
    z = h @ w2 + b2
    p = sigmoid(z)
    ll = np.logaddexp(0.0, z) - y * z
    loss = float(ll.mean()) + 0.5 * reg_l2 * (float(np.sum(W1 * W1)) + float(np.sum(w2 * w2)))
    dz = (p - y) / n
    gw2 = h.T @ dz + reg_l2 * w2
    gb2 = float(dz.sum())
    dh = np.outer(dz, w2) * (1.0 - h * h)
    gW1 = X.T @ dh + reg_l2 * W1
    gb1 = dh.sum(axis=0)
    return loss, np.concatenate([gW1.ravel(), gb1, gw2, [gb2]])

  res = minimize(loss_and_grad, init, jac=True, method='L-BFGS-B', options={'maxiter': 400})
  return unpack(res.x)


def predict_mlp_binary(params, X):
  W1, b1, w2, b2 = params
  return sigmoid(np.tanh(X @ W1 + b1) @ w2 + b2)


def fit_mlp_reg(X, y, hidden_dim=24, reg_l2=0.5, seed=42):
  """Compact 1-hidden-layer tanh MLP regressor with L2 weight decay trained by L-BFGS-B."""
  n, d = X.shape
  rng = np.random.default_rng(seed)
  init = np.concatenate(
    [
      rng.normal(0.0, np.sqrt(1.0 / d), size=d * hidden_dim),
      np.zeros(hidden_dim),
      rng.normal(0.0, np.sqrt(1.0 / hidden_dim), size=hidden_dim),
      np.array([float(y.mean())]),
    ]
  )
  s1 = d * hidden_dim
  s2 = s1 + hidden_dim
  s3 = s2 + hidden_dim

  def unpack(params):
    return params[:s1].reshape(d, hidden_dim), params[s1:s2], params[s2:s3], params[s3]

  def loss_and_grad(params):
    W1, b1, w2, b2 = unpack(params)
    h = np.tanh(X @ W1 + b1)
    pred = h @ w2 + b2
    err = pred - y
    loss = 0.5 * float(np.mean(err * err)) + 0.5 * reg_l2 * (float(np.sum(W1 * W1)) + float(np.sum(w2 * w2)))
    dz = err / n
    gw2 = h.T @ dz + reg_l2 * w2
    gb2 = float(dz.sum())
    dh = np.outer(dz, w2) * (1.0 - h * h)
    gW1 = X.T @ dh + reg_l2 * W1
    gb1 = dh.sum(axis=0)
    return loss, np.concatenate([gW1.ravel(), gb1, gw2, [gb2]])

  res = minimize(loss_and_grad, init, jac=True, method='L-BFGS-B', options={'maxiter': 400})
  return unpack(res.x)


def predict_mlp_reg(params, X):
  W1, b1, w2, b2 = params
  return np.tanh(X @ W1 + b1) @ w2 + b2


def build_feature_views(z):
  """Build ablated feature views from extracted Scarab feature archive."""
  hidden = z['hidden'].astype(np.float64)
  parsed = z['parsed'].astype(np.float64)
  d1 = z['feat_delta1s'].astype(np.float64)
  d2 = z['feat_delta2s'].astype(np.float64)
  m1 = z['feat_mean1s'].astype(np.float64)
  return {
    'hidden_only': hidden,
    'parsed_only': parsed,
    'hidden_parsed': np.hstack([hidden, parsed]),
    'hidden_temporal_parsed': np.hstack([hidden, d1, d2, m1, parsed]),
  }


def stratified_split(regimes, dev_frac=0.2, seed=20261219):
  rng = np.random.default_rng(seed)
  tr_idx, dv_idx = [], []
  for reg in sorted(set(regimes)):
    idx = np.flatnonzero(np.array(regimes) == reg)
    perm = rng.permutation(idx)
    n_dev = max(2, int(round(len(perm) * dev_frac)))
    dv_idx.extend(perm[:n_dev].tolist())
    tr_idx.extend(perm[n_dev:].tolist())
  return np.array(sorted(tr_idx)), np.array(sorted(dv_idx))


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


def calibrate_policy_on_dev(p_stop_dev, a_hat_dev, scarab_dev, obs_dev, regimes_dev, *, moving_only=False):
  """Select gating threshold and braking mode strictly on probe_dev (never test sets!)."""
  best = None
  stop_mask = np.array([r == 'stop' for r in regimes_dev])
  nonstop_mask = np.array([r == 'cruise' for r in regimes_dev]) if moving_only else np.array([r in ('cruise', 'depart') for r in regimes_dev])
  for mode in ('fixed_1.5', 'continuous_reg', 'blend_reg', 'soft_continuous'):
    taus = np.linspace(0.35, 0.85, 21) if mode != 'soft_continuous' else np.linspace(0.25, 0.70, 10)
    for tau in taus:
      preds = []
      for i in range(len(p_stop_dev)):
        p = float(p_stop_dev[i])
        base = scarab_dev[i]
        v0 = float(np.linalg.norm(base[0]))
        if moving_only and v0 < 2.0:
          preds.append(base.copy())
          continue
        if p < tau:
          preds.append(base.copy())
        else:
          if mode == 'fixed_1.5':
            a = 1.5
          elif mode == 'continuous_reg':
            a = float(np.clip(a_hat_dev[i], 0.8, 2.8))
          elif mode == 'blend_reg':
            a = float(np.clip(0.5 * 1.5 + 0.5 * a_hat_dev[i], 1.0, 2.5))
          else:
            # Smooth probability-scaled deceleration above threshold tau.
            weight = float(np.clip((p - tau) / max(1.0 - tau, 0.15), 0.0, 1.0))
            a = float(np.clip(weight * max(float(a_hat_dev[i]), 1.4), 0.0, 2.5))
          hold = (not moving_only) and v0 < 1.0 and p >= max(tau, 0.6)
          preds.append(apply_braking(base, a, hold_still=hold))
      preds = np.asarray(preds)
      last_steps = np.linalg.norm(preds[:, 4] - preds[:, 3], axis=1)
      end_errs = np.linalg.norm(preds[:, 4] - obs_dev[:, 4], axis=1)
      ades = np.linalg.norm(preds - obs_dev, axis=2).mean(axis=1)
      stop_passes = int(((last_steps[stop_mask] <= 1.0) & (end_errs[stop_mask] <= 5.0)).sum())
      false_stills = int((last_steps[nonstop_mask] <= 1.0).sum())
      mean_ade = float(ades.mean())
      score = stop_passes * 2.0 - false_stills * 5.0 - mean_ade
      cand = {
        'mode': mode,
        'moving_only': moving_only,
        'tau': round(float(tau), 4),
        'dev_stop_passes': stop_passes,
        'dev_stop_n': int(stop_mask.sum()),
        'dev_false_stills': false_stills,
        'dev_nonstop_n': int(nonstop_mask.sum()),
        'dev_mean_ade_m': round(mean_ade, 3),
        'score': round(float(score), 4),
      }
      if best is None or cand['score'] > best['score']:
        best = cand
  return best


def apply_probe_policy(base_xy, p_stop, a_hat, cfg):
  v0 = float(np.linalg.norm(base_xy[0]))
  moving_only = bool(cfg.get('moving_only', False))
  if moving_only and v0 < 2.0:
    return base_xy.copy()
  if p_stop < cfg['tau']:
    return base_xy.copy()
  mode = cfg['mode']
  if mode == 'fixed_1.5':
    a = 1.5
  elif mode == 'continuous_reg':
    a = float(np.clip(a_hat, 0.8, 2.8))
  elif mode == 'blend_reg':
    a = float(np.clip(0.5 * 1.5 + 0.5 * a_hat, 1.0, 2.5))
  else:
    weight = float(np.clip((p_stop - cfg['tau']) / max(1.0 - cfg['tau'], 0.15), 0.0, 1.0))
    a = float(np.clip(weight * max(float(a_hat), 1.4), 0.0, 2.5))
  hold = (not moving_only) and v0 < 1.0 and p_stop >= max(cfg['tau'], 0.6)
  return apply_braking(base_xy, a, hold_still=hold)


def render_markdown(rep):
  lines = [
    '# Frozen-Scarab Lightweight Stop & Deceleration Probe Report',
    '',
    'Tests whether stop/deceleration/departure intent is linearly or nonlinearly readable from frozen Scarab ',
    'internal representations (`hidden_state` 512-d, temporal `state_feat_q` deltas, and parsed heads) ',
    'trained **strictly on disjoint AV2 `train/` clips** (zero overlap with frozen test sets `C`, `E`, `S`, or `R01..R20`).',
    '',
    f"- **Disjoint pool:** {rep['dataset']['total']} recordings (`{rep['dataset']['train_n']}` train / `{rep['dataset']['dev_n']}` dev, 1 clip/recording, counts: `{rep['dataset']['counts']}`).",
    '- **Hyperparameter & threshold calibration:** Done strictly on `probe_dev`; frozen test sets `C`/`E`/`S` evaluated once.',
    '',
    '## 1. Representation Separability (Stop-vs-Move Classification & Decel Regression)',
    '',
    '| Probe Variant | Dev Stop AUC | Dev Decel MAE | Frozen `E` Stop AUC (`all` / `mov`) | Frozen `S` Stop AUC | Frozen `C` Slowdown AUC | Dev Policy (`mode`, `tau`) | Dev Stop Pass / False Still |',
    '|---|---:|---:|---:|---:|---:|---|---|',
  ]
  for name, p in rep['probes'].items():
    fmt_a = lambda v: '—' if v is None else f'{v:.3f}'
    cfg = p['dev_policy']
    lines.append(
      f"| `{name}` | {fmt_a(p['dev_stop_auc'])} | {p['dev_decel_mae']:.3f} m/s² | "
      f"{fmt_a(p['test_auc']['E_stop'])} / {fmt_a(p['test_auc']['E_moving_stop'])} | {fmt_a(p['test_auc']['S_stop'])} | {fmt_a(p['test_auc']['C_slow'])} | "
      f"`{cfg['mode']}`, `τ={cfg['tau']:.2f}` | {cfg['dev_stop_passes']}/{cfg['dev_stop_n']} · {cfg['dev_false_stills']}/{cfg['dev_nonstop_n']} |"
    )

  lines += [
    '',
    '## 2. Departure Separability on Near-Stationary Clips (`hold_still` vs `depart`)',
    '',
  ]
  for name, dinfo in rep['depart_probe'].items():
    fmt_a = lambda v: '—' if v is None else f'{v:.3f}'
    lines.append(f"- **`{name}`**: dev depart AUC = **{fmt_a(dinfo['dev_auc'])}** (`n={dinfo['dev_n']}`), frozen `E` near-still depart AUC = **{fmt_a(dinfo['E_near_still_auc'])}** (`n={dinfo['E_near_still_n']}`).")

  lines += [
    '',
    '## 3. Frozen Benchmark Evaluation (`C`, `E`, `S` — Zero Tuning on Test Sets)',
    '',
  ]
  for code in ('C', 'E', 'S'):
    st = rep['frozen_eval'][code]
    lines.append(f'### Set `{code}`')
    lines.append('')
    for g, models in st.items():
      first = next(iter(models.values()))
      has_extra = 'clear_and_progress' in first
      lines.append(f"#### `{code}/{g}` (`n={first['n']}`)")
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
  t0 = time.time()
  tr_meta = json.loads((PROBE_DIR / 'train_meta.json').read_text())
  te_meta = json.loads((PROBE_DIR / 'test_meta.json').read_text())
  tr_z = np.load(PROBE_DIR / 'train_features.npz')
  te_z = np.load(PROBE_DIR / 'test_features.npz')

  regimes = [c['regime'] for c in tr_meta['clips']]
  tr_idx, dv_idx = stratified_split(regimes, dev_frac=0.2, seed=20261219)
  print(f'Split disjoint train pool ({len(regimes)} clips) -> train={len(tr_idx)}, dev={len(dv_idx)}', flush=True)

  y_stop_all = np.array([1.0 if c['obs_last_step'] <= 1.0 else 0.0 for c in tr_meta['clips']], dtype=np.float64)
  y_decel_all = tr_z['opt_decel'].astype(np.float64)
  scarab_all = tr_z['scarab_xy'].astype(np.float64)
  obs_all = tr_z['obs_xy'].astype(np.float64)

  tr_views = build_feature_views(tr_z)
  te_views = build_feature_views(te_z)

  # Frozen test ground-truth labels for AUC diagnostics (computed AFTER training, never used to fit!).
  te_cases = te_meta['cases']
  te_scarab = te_z['scarab_xy'].astype(np.float64)
  te_obs = te_z['obs_xy'].astype(np.float64)
  te_obs_last = np.linalg.norm(te_obs[:, 4] - te_obs[:, 3], axis=1)
  # Retrospective slowdown label only. This is not an input to the estimator.
  observed_first_second = np.linalg.norm(te_obs[:, 0], axis=1)
  te_obs_slow = (observed_first_second - te_obs_last) >= 2.0

  idx_e_all = np.array([i for i, c in enumerate(te_cases) if c['study'] == 'E'])
  idx_e_mov = np.array([i for i in idx_e_all if np.linalg.norm(te_scarab[i, 0]) >= 2.0])
  idx_s_all = np.array([i for i, c in enumerate(te_cases) if c['study'] == 'S'])
  idx_c_all = np.array([i for i, c in enumerate(te_cases) if c['study'] == 'C'])

  # Probe configurations to train and ablate (both pooled all-regime and moving-approach-only!).
  probe_specs = [
    ('Linear(hidden_512)', 'hidden_only', 'linear', False),
    ('Linear(parsed_64)', 'parsed_only', 'linear', False),
    ('Linear(hidden+parsed)', 'hidden_parsed', 'linear', False),
    ('Linear(hidden+temp+parsed)', 'hidden_temporal_parsed', 'linear', False),
    ('MLP(hidden_512)', 'hidden_only', 'mlp', False),
    ('Moving Linear(hidden_512)', 'hidden_only', 'linear', True),
    ('Moving Linear(hidden+parsed)', 'hidden_parsed', 'linear', True),
    ('Moving MLP(hidden+parsed)', 'hidden_parsed', 'mlp', True),
  ]

  mov_mask_all = np.array([r in ('stop', 'slowdown', 'cruise') for r in regimes])
  tr_mov_idx = np.array([i for i in tr_idx if mov_mask_all[i]])
  dv_mov_idx = np.array([i for i in dv_idx if mov_mask_all[i]])

  probes_report = {}
  test_preds_by_probe = {}
  test_probs_by_probe = {}

  for pname, view_key, family, moving_only in probe_specs:
    fit_tr = tr_mov_idx if moving_only else tr_idx
    fit_dv = dv_mov_idx if moving_only else dv_idx
    X_all = tr_views[view_key]
    X_te = te_views[view_key]
    std = Standardizer().fit(X_all[fit_tr])
    Xtr = std.transform(X_all[fit_tr])
    Xdv = std.transform(X_all[fit_dv])
    Xte = std.transform(X_te)

    # 1. Stop classifier tuned strictly on probe_dev AUC.
    best_cls = None
    if family == 'linear':
      for reg in (0.01, 0.05, 0.2, 1.0, 5.0, 20.0, 100.0):
        w, b = fit_logistic(Xtr, y_stop_all[fit_tr], reg)
        p_dv = sigmoid(Xdv @ w + b)
        auc = roc_auc(y_stop_all[fit_dv], p_dv)
        if best_cls is None or auc > best_cls['auc']:
          best_cls = {'reg': reg, 'auc': auc, 'p_dv': p_dv, 'p_te': sigmoid(Xte @ w + b)}
    else:
      for reg in (0.05, 0.2, 1.0, 3.0, 10.0):
        params = fit_mlp_binary(Xtr, y_stop_all[fit_tr], hidden_dim=24, reg_l2=reg, seed=42)
        p_dv = predict_mlp_binary(params, Xdv)
        auc = roc_auc(y_stop_all[fit_dv], p_dv)
        if best_cls is None or auc > best_cls['auc']:
          best_cls = {'reg': reg, 'auc': auc, 'p_dv': p_dv, 'p_te': predict_mlp_binary(params, Xte)}

    # 2. Continuous deceleration regressor tuned strictly on probe_dev MAE.
    best_reg = None
    if family == 'linear':
      for reg in (1.0, 10.0, 50.0, 200.0, 1000.0, 5000.0):
        w, b = fit_ridge(Xtr, y_decel_all[fit_tr], reg)
        a_dv = np.clip(Xdv @ w + b, 0.0, 3.5)
        mae = float(np.mean(np.abs(a_dv - y_decel_all[fit_dv])))
        if best_reg is None or mae < best_reg['mae']:
          best_reg = {'reg': reg, 'mae': mae, 'a_dv': a_dv, 'a_te': np.clip(Xte @ w + b, 0.0, 3.5)}
    else:
      for reg in (0.1, 0.5, 2.0, 8.0, 25.0):
        params = fit_mlp_reg(Xtr, y_decel_all[fit_tr], hidden_dim=24, reg_l2=reg, seed=42)
        a_dv = np.clip(predict_mlp_reg(params, Xdv), 0.0, 3.5)
        mae = float(np.mean(np.abs(a_dv - y_decel_all[fit_dv])))
        if best_reg is None or mae < best_reg['mae']:
          best_reg = {'reg': reg, 'mae': mae, 'a_dv': a_dv, 'a_te': np.clip(predict_mlp_reg(params, Xte), 0.0, 3.5)}

    # 3. Calibrate gating policy strictly on probe_dev.
    dev_policy = calibrate_policy_on_dev(
      best_cls['p_dv'],
      best_reg['a_dv'],
      scarab_all[fit_dv],
      obs_all[fit_dv],
      [regimes[i] for i in fit_dv],
      moving_only=moving_only,
    )

    # 4. Evaluate frozen test AUCs and test trajectories ONCE.
    p_te = best_cls['p_te']
    a_te = best_reg['a_te']
    test_probs_by_probe[pname] = {'p_stop': p_te, 'a_hat': a_te}
    test_preds_by_probe[pname] = np.asarray(
      [apply_probe_policy(te_scarab[i], float(p_te[i]), float(a_te[i]), dev_policy) for i in range(len(te_cases))]
    )

    probes_report[pname] = {
      'feature_dim': int(X_all.shape[1]),
      'cls_reg': best_cls['reg'],
      'reg_l2': best_reg['reg'],
      'dev_stop_auc': round(float(best_cls['auc']), 4),
      'dev_decel_mae': round(float(best_reg['mae']), 4),
      'dev_policy': dev_policy,
      'test_auc': {
        'E_stop': round(float(roc_auc((te_obs_last[idx_e_all] <= 1.0).astype(int), p_te[idx_e_all])), 4),
        'E_moving_stop': round(float(roc_auc((te_obs_last[idx_e_mov] <= 1.0).astype(int), p_te[idx_e_mov])), 4),
        'S_stop': round(float(roc_auc((te_obs_last[idx_s_all] <= 1.0).astype(int), p_te[idx_s_all])), 4),
        'C_slow': round(float(roc_auc(te_obs_slow[idx_c_all].astype(int), p_te[idx_c_all])), 4),
      },
    }
    print(
      f"{pname:28s} | dev AUC={best_cls['auc']:.3f} MAE={best_reg['mae']:.3f} | "
      f"E AUC={probes_report[pname]['test_auc']['E_stop']:.3f} S AUC={probes_report[pname]['test_auc']['S_stop']:.3f} | "
      f"dev_pol={dev_policy['mode']} tau={dev_policy['tau']:.2f} ({dev_policy['dev_stop_passes']}/{dev_policy['dev_stop_n']} stop, {dev_policy['dev_false_stills']} fp)",
      flush=True,
    )

  # Departure probe on near-stationary clips (hold_still vs depart).
  still_mask_tr = np.array([regimes[i] in ('hold_still', 'depart') for i in tr_idx])
  still_mask_dv = np.array([regimes[i] in ('hold_still', 'depart') for i in dv_idx])
  tr_dep_idx = tr_idx[still_mask_tr]
  dv_dep_idx = dv_idx[still_mask_dv]
  y_dep_tr = np.array([1.0 if regimes[i] == 'depart' else 0.0 for i in tr_dep_idx])
  y_dep_dv = np.array([1.0 if regimes[i] == 'depart' else 0.0 for i in dv_dep_idx])
  # Frozen E near-still clips (Scarab v0 < 1.5 m/s)
  e_near_idx = np.array([i for i in idx_e_all if np.linalg.norm(te_scarab[i, 0]) < 1.5])
  y_e_near_dep = np.array([1 if (te_obs[i, 4, 0] >= 5.0 and te_obs_last[i] >= 2.0) else 0 for i in e_near_idx])

  depart_report = {}
  for dname, view_key in [('Linear(hidden_512)', 'hidden_only'), ('Linear(hidden+temp+parsed)', 'hidden_temporal_parsed')]:
    X_all = tr_views[view_key]
    std = Standardizer().fit(X_all[tr_dep_idx])
    Xtr = std.transform(X_all[tr_dep_idx])
    Xdv = std.transform(X_all[dv_dep_idx])
    Xte = std.transform(te_views[view_key][e_near_idx])
    best = None
    for reg in (0.05, 0.2, 1.0, 5.0, 20.0):
      w, b = fit_logistic(Xtr, y_dep_tr, reg)
      auc = roc_auc(y_dep_dv, sigmoid(Xdv @ w + b))
      if best is None or auc > best['auc']:
        best = {'auc': auc, 'e_auc': roc_auc(y_e_near_dep, sigmoid(Xte @ w + b))}
    depart_report[dname] = {
      'dev_n': int(len(dv_dep_idx)),
      'dev_auc': round(float(best['auc']), 4) if best['auc'] is not None else None,
      'E_near_still_n': int(len(e_near_idx)),
      'E_near_still_auc': round(float(best['e_auc']), 4) if best['e_auc'] is not None else None,
    }

  # Full frozen benchmark scoring across C, E, S for Scarab, Springbok, and probe variants.
  selected_probes = [
    'Linear(hidden_512)',
    'Linear(parsed_64)',
    'Linear(hidden+parsed)',
    'Moving Linear(hidden_512)',
    'Moving Linear(hidden+parsed)',
    'Moving MLP(hidden+parsed)',
  ]
  specs = [
    ('C', ADV / 'bench/results/trajectories.json', None, None, None, ('fixed', 'enriched')),
    (
      'E',
      ADV / 'study/results/trajectories.json',
      ADV / 'study/selection.json',
      ADV / 'study/task/sealed/index.json',
      ADV / 'study/raw',
      ('stop', 'stopped_car', 'red_light', 'depart', 'green_light', 'conflict', 'control'),
    ),
    (
      'S',
      ADV / 'study/signals/results/trajectories.json',
      ADV / 'study/signals/selection.json',
      ADV / 'study/signals/task/sealed/index.json',
      ADV / 'study/raw',
      ('stop', 'red_light', 'move', 'green_approach'),
    ),
  ]

  case_to_idx = {c['case']: i for i, c in enumerate(te_cases)}
  frozen_eval = {}
  for code, traj_p, sel_p, idx_p, raw_dir, groups in specs:
    trajs = json.loads(traj_p.read_text())
    has_actors = sel_p is not None
    scenes = {}
    if has_actors:
      roles = json.loads(sel_p.read_text())
      index = json.loads(idx_p.read_text())
      for t in trajs:
        k = t['case']
        sc = Scene((raw_dir / roles[k]['record']).resolve())
        scenes[k] = sc.actors(sc.seconds(index[k]['stamp']))

    rows = []
    model_list = ['Scarab', 'Springbok', *[f'Scarab + {p}' for p in selected_probes]]
    for t in trajs:
      k = t['case']
      ti = case_to_idx[k]
      truth = xy(t['observed'])
      actors = scenes.get(k)
      preds = {
        'Scarab': xy(t['forecasts']['Scarab']),
        'Springbok': xy(t['forecasts']['Springbok']),
      }
      for p in selected_probes:
        preds[f'Scarab + {p}'] = test_preds_by_probe[p][ti]
      for mname, path in preds.items():
        st = _eval_row(path, truth, actors=actors)
        st['end_dx_m'] = float(path[4, 0] - truth[4, 0])
        rows.append({'case': k, 'panel': t['panel'], 'subtype': t.get('subtype', ''), 'model': mname, **st})

    frozen_eval[code] = {}
    for g in groups:
      g_rows = [r for r in rows if g in (r['panel'], r['subtype'])]
      if not g_rows:
        continue
      frozen_eval[code][g] = {m: _summarize_group([r for r in g_rows if r['model'] == m], has_actors) for m in model_list}

  # Save per-case probe predictions for downstream inspection / Drive-Lab integration.
  per_case_out = {}
  best_probe_name = max(probes_report, key=lambda k: probes_report[k]['dev_policy']['score'])
  for i, c in enumerate(te_cases):
    per_case_out[c['case']] = {
      'study': c['study'],
      'panel': c['panel'],
      'subtype': c['subtype'],
      'best_probe': best_probe_name,
      'p_stop': round(float(test_probs_by_probe[best_probe_name]['p_stop'][i]), 4),
      'a_hat': round(float(test_probs_by_probe[best_probe_name]['a_hat'][i]), 3),
    }

  report = {
    'dataset': {
      'total': len(regimes),
      'train_n': int(len(tr_idx)),
      'dev_n': int(len(dv_idx)),
      'counts': tr_meta['counts'],
      'disjoint_verified': tr_meta['disjoint_verified'],
    },
    'best_probe_by_dev': best_probe_name,
    'probes': probes_report,
    'depart_probe': depart_report,
    'frozen_eval': frozen_eval,
    'per_case_best_probe': per_case_out,
    'elapsed_s': round(time.time() - t0, 2),
  }

  OUT.mkdir(parents=True, exist_ok=True)
  (OUT / 'probe-report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
  (OUT / 'probe-report.md').write_text(render_markdown(report))
  print(f'Wrote {OUT / "probe-report.json"} and .md (best dev probe: {best_probe_name}) in {time.time() - t0:.1f}s', flush=True)


if __name__ == '__main__':
  main()
