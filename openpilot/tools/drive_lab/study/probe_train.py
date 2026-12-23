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
import time

import numpy as np
from scipy.optimize import minimize

from openpilot.tools.trajectory_lab.compare import xy

from study import suite

PROBE_DIR = suite.ADV / 'study/probe'
MOVING = ('stop', 'sig_stop', 'slowdown', 'cruise', 'sig_move')


def apply_braking(base_xy, decel_mps2, *, hold_still=False, stop_dist_m=None):
  """Apply smooth longitudinal braking along base_xy polyline, preserving lateral geometry."""
  p = xy(base_xy)
  if hold_still:
    return np.zeros_like(p)
  if decel_mps2 <= 1e-6 and stop_dist_m is None:
    return p.copy()
  v0 = float(np.linalg.norm(p[0]))
  if v0 < 0.05:
    return p.copy()
  a = float(decel_mps2)
  if stop_dist_m is not None and stop_dist_m > 0.5:
    a = max(a, 0.5 * v0 * v0 / float(stop_dist_m))
  return suite.brake(p, float(np.clip(a, 0.4, 3.5)))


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


def _fit_mlp(X, y, hidden_dim, reg_l2, seed, start, point_loss):
  """Compact 1-hidden-layer tanh MLP with L2 weight decay trained by L-BFGS-B."""
  n, d = X.shape
  rng = np.random.default_rng(seed)
  first = rng.normal(0.0, np.sqrt(1.0 / d), size=d * hidden_dim)
  second = rng.normal(0.0, np.sqrt(1.0 / hidden_dim), size=hidden_dim)
  init = np.concatenate([first, np.zeros(hidden_dim), second, np.array([start])])
  s1 = d * hidden_dim
  s2 = s1 + hidden_dim
  s3 = s2 + hidden_dim

  def unpack(params):
    return params[:s1].reshape(d, hidden_dim), params[s1:s2], params[s2:s3], params[s3]

  def loss_and_grad(params):
    W1, b1, w2, b2 = unpack(params)
    h = np.tanh(X @ W1 + b1)
    value, slope = point_loss(h @ w2 + b2)
    loss = value + 0.5 * reg_l2 * (float(np.sum(W1 * W1)) + float(np.sum(w2 * w2)))
    dz = slope / n
    dh = np.outer(dz, w2) * (1.0 - h * h)
    return loss, np.concatenate([(X.T @ dh + reg_l2 * W1).ravel(), dh.sum(axis=0), h.T @ dz + reg_l2 * w2, [float(dz.sum())]])

  res = minimize(loss_and_grad, init, jac=True, method='L-BFGS-B', options={'maxiter': 400})
  return unpack(res.x)


def fit_mlp_binary(X, y, hidden_dim=24, reg_l2=0.1, seed=42):
  return _fit_mlp(X, y, hidden_dim, reg_l2, seed, 0.0, lambda z: (float((np.logaddexp(0.0, z) - y * z).mean()), sigmoid(z) - y))


def fit_mlp_reg(X, y, hidden_dim=24, reg_l2=0.5, seed=42):
  return _fit_mlp(X, y, hidden_dim, reg_l2, seed, float(y.mean()), lambda z: (0.5 * float(np.mean((z - y) * (z - y))), z - y))


def predict_mlp_reg(params, X):
  W1, b1, w2, b2 = params
  return np.tanh(X @ W1 + b1) @ w2 + b2


def predict_mlp_binary(params, X):
  return sigmoid(predict_mlp_reg(params, X))


def fit_stop(X, y, reg, family='linear'):
  """Fit a stop classifier on standardized features. Returns a function that gives the stop probability."""
  if family == 'mlp':
    params = fit_mlp_binary(X, y, hidden_dim=24, reg_l2=reg, seed=42)
    return lambda Z: predict_mlp_binary(params, Z)
  w, b = fit_logistic(X, y, reg)
  return lambda Z: sigmoid(Z @ w + b)


def fit_decel(X, y, reg, family='linear'):
  """Fit a deceleration regressor on standardized features. Returns a function that gives the deceleration in m/s^2."""
  if family == 'mlp':
    params = fit_mlp_reg(X, y, hidden_dim=24, reg_l2=reg, seed=42)
    return lambda Z: np.clip(predict_mlp_reg(params, Z), 0.0, 3.5)
  w, b = fit_ridge(X, y, reg)
  return lambda Z: np.clip(Z @ w + b, 0.0, 3.5)


def stop_labels(clips):
  return np.array([1.0 if c['obs_last_step'] <= 1.0 else 0.0 for c in clips], dtype=np.float64)


def moving_rows(rows, regimes):
  return np.array([i for i in rows if regimes[i] in MOVING])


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


def score_policy(cfg, p_stop, a_hat, scarab, obs, stop_mask, nonstop_mask):
  """Score one gating policy on development clips. Scores are comparable only on the same clips."""
  preds = np.asarray([apply_probe_policy(scarab[i], float(p_stop[i]), float(a_hat[i]), cfg) for i in range(len(p_stop))])
  last_steps = np.linalg.norm(preds[:, 4] - preds[:, 3], axis=1)
  end_errs = np.linalg.norm(preds[:, 4] - obs[:, 4], axis=1)
  ades = np.linalg.norm(preds - obs, axis=2).mean(axis=1)
  stop_passes = int(((last_steps[stop_mask] <= 1.0) & (end_errs[stop_mask] <= 5.0)).sum())
  false_stills = int((last_steps[nonstop_mask] <= 1.0).sum())
  mean_ade = float(ades.mean())
  return {
    'dev_stop_passes': stop_passes,
    'dev_stop_n': int(stop_mask.sum()),
    'dev_false_stills': false_stills,
    'dev_nonstop_n': int(nonstop_mask.sum()),
    'dev_mean_ade_m': round(mean_ade, 3),
    'score': round(float(stop_passes * 2.0 - false_stills * 5.0 - mean_ade), 4),
  }


def calibrate_policy_on_dev(p_stop_dev, a_hat_dev, scarab_dev, obs_dev, regimes_dev, *, moving_only=False):
  """Select gating threshold and braking mode strictly on probe_dev (never test sets!)."""
  best = None
  stop_mask = np.isin(regimes_dev, ['stop'])
  nonstop_mask = np.isin(regimes_dev, ['cruise'] if moving_only else ['cruise', 'depart'])
  for mode in ('fixed_1.5', 'continuous_reg', 'blend_reg', 'soft_continuous'):
    taus = np.linspace(0.35, 0.85, 21) if mode != 'soft_continuous' else np.linspace(0.25, 0.70, 10)
    for tau in taus:
      cfg = {'mode': mode, 'moving_only': moving_only, 'tau': tau}
      cand = cfg | {'tau': round(float(tau), 4)} | score_policy(cfg, p_stop_dev, a_hat_dev, scarab_dev, obs_dev, stop_mask, nonstop_mask)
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


def frozen_groups(cases, scarab, obs):
  """Frozen-test labels, used after training to report AUCs. `slow` is a retrospective label and never an input."""
  last = np.linalg.norm(obs[:, 4] - obs[:, 3], axis=1)
  slow = (np.linalg.norm(obs[:, 0], axis=1) - last) >= 2.0
  rows = {code: np.array([i for i, c in enumerate(cases) if c['study'] == code]) for code in 'CES'}
  moving = np.array([i for i in rows['E'] if np.linalg.norm(scarab[i, 0]) >= 2.0])
  return last, {'E_stop': (last <= 1.0, rows['E']), 'E_moving_stop': (last <= 1.0, moving), 'S_stop': (last <= 1.0, rows['S']), 'C_slow': (slow, rows['C'])}


def frozen_aucs(groups, p_stop):
  return {name: round(float(roc_auc(label[rows].astype(int), p_stop[rows])), 4) for name, (label, rows) in groups.items()}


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
    '- **Image range:** Argoverse images enter the models with limited-range brightness (16 to 235). openpilot cameras and the simulator use the full range (0 to 255).',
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
  for code, groups in rep['frozen_eval'].items():
    lines += [f'### Set `{code}`', '', *suite.tables(code, groups, '####')]
  return lines


def main():
  t0 = time.time()
  tr_meta = json.loads((PROBE_DIR / 'train_meta.json').read_text())
  te_meta = json.loads((PROBE_DIR / 'test_meta.json').read_text())
  tr_z = np.load(PROBE_DIR / 'train_features.npz')
  te_z = np.load(PROBE_DIR / 'test_features.npz')

  regimes = [c['regime'] for c in tr_meta['clips']]
  tr_idx, dv_idx = stratified_split(regimes, dev_frac=0.2, seed=20261219)
  print(f'Split disjoint train pool ({len(regimes)} clips) -> train={len(tr_idx)}, dev={len(dv_idx)}', flush=True)

  y_stop_all = stop_labels(tr_meta['clips'])
  y_decel_all = tr_z['opt_decel'].astype(np.float64)
  scarab_all = tr_z['scarab_xy'].astype(np.float64)
  obs_all = tr_z['obs_xy'].astype(np.float64)

  tr_views = build_feature_views(tr_z)
  te_views = build_feature_views(te_z)

  # Frozen test ground-truth labels for AUC diagnostics (computed AFTER training, never used to fit!).
  te_cases = te_meta['cases']
  te_scarab = te_z['scarab_xy'].astype(np.float64)
  te_obs = te_z['obs_xy'].astype(np.float64)
  te_obs_last, groups = frozen_groups(te_cases, te_scarab, te_obs)
  idx_e_all = groups['E_stop'][1]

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

  tr_mov_idx = moving_rows(tr_idx, regimes)
  dv_mov_idx = moving_rows(dv_idx, regimes)
  dv_regimes = [regimes[i] for i in dv_idx]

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
    for reg in (0.01, 0.05, 0.2, 1.0, 5.0, 20.0, 100.0) if family == 'linear' else (0.05, 0.2, 1.0, 3.0, 10.0):
      p_stop = fit_stop(Xtr, y_stop_all[fit_tr], reg, family)
      p_dv = p_stop(Xdv)
      auc = roc_auc(y_stop_all[fit_dv], p_dv)
      if best_cls is None or auc > best_cls['auc']:
        best_cls = {'reg': reg, 'auc': auc, 'p_dv': p_dv, 'predict': p_stop}

    # 2. Continuous deceleration regressor tuned strictly on probe_dev MAE.
    best_reg = None
    for reg in (1.0, 10.0, 50.0, 200.0, 1000.0, 5000.0) if family == 'linear' else (0.1, 0.5, 2.0, 8.0, 25.0):
      decel = fit_decel(Xtr, y_decel_all[fit_tr], reg, family)
      a_dv = decel(Xdv)
      mae = float(np.mean(np.abs(a_dv - y_decel_all[fit_dv])))
      if best_reg is None or mae < best_reg['mae']:
        best_reg = {'reg': reg, 'mae': mae, 'a_dv': a_dv, 'predict': decel}

    # 3. Calibrate gating policy strictly on probe_dev.
    dev_policy = calibrate_policy_on_dev(
      best_cls['p_dv'],
      best_reg['a_dv'],
      scarab_all[fit_dv],
      obs_all[fit_dv],
      [regimes[i] for i in fit_dv],
      moving_only=moving_only,
    )
    # The pooled and moving probes calibrate on different clips, so compare every chosen policy on the whole of probe_dev.
    Xdv_full = std.transform(X_all[dv_idx])
    full = score_policy(
      dev_policy,
      best_cls['predict'](Xdv_full),
      best_reg['predict'](Xdv_full),
      scarab_all[dv_idx],
      obs_all[dv_idx],
      np.isin(dv_regimes, ['stop']),
      np.isin(dv_regimes, ['cruise', 'depart']),
    )

    # 4. Evaluate frozen test AUCs and test trajectories ONCE.
    p_te = best_cls['predict'](Xte)
    a_te = best_reg['predict'](Xte)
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
      'dev_policy_full_score': full['score'],
      'test_auc': frozen_aucs(groups, p_te),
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
  case_to_idx = {c['case']: i for i, c in enumerate(te_cases)}
  frozen_eval = {}
  for code, names in suite.GROUPS.items():
    trajs, actors = suite.cases(code)
    frozen_eval[code] = suite.score(
      trajs,
      actors,
      lambda t: suite.forecasts(t) | {f'Scarab + {p}': test_preds_by_probe[p][case_to_idx[t['case']]] for p in selected_probes},
      names,
    )

  # Save per-case probe predictions for downstream inspection / Drive-Lab integration.
  per_case_out = {}
  best_probe_name = max(probes_report, key=lambda k: probes_report[k]['dev_policy_full_score'])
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

  suite.write('probe-report', report, render_markdown(report))


if __name__ == '__main__':
  main()
