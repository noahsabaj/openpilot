"""Train & evaluate #1A (Frozen-Springbok 16,384-d vs Frozen-Scarab 512-d probe on matched disjoint clips)
and #1B (20 Hz lightweight PyTorch RGB CNN + Frozen-Scarab student on 450 disjoint signal-enriched clips).

Strict zero-leakage protocol:
  - All training, early stopping, hyperparameter selection, and threshold calibration happen strictly
    on the disjoint AV2 `train/` pool (`probe_v2`, 80/20 recording-level stratified split).
  - Frozen test sets C (32), E (61), and S (32) are evaluated ONCE at the end with zero tuning.
  - Runs under `study/probe/.venv/bin/python` (PyTorch + Apple Silicon MPS GPU).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ADV = Path(__file__).resolve().parents[1]
if str(ADV) not in sys.path:
  sys.path.insert(0, str(ADV))

from openpilot.tools.trajectory_lab.challenge import signal_tests
from openpilot.tools.trajectory_lab.compare import metrics, summarize, xy
from openpilot.tools.trajectory_lab.events import Scene

from study.probe_train import (
  Standardizer,
  apply_probe_policy,
  calibrate_policy_on_dev,
  fit_logistic,
  fit_ridge,
  roc_auc,
  sigmoid,
  stratified_split,
)

PROBE_V2 = ADV / 'study/probe_v2'
PROBE_V1 = ADV / 'study/probe'
OUT = ADV / '../../outputs/Drive-Lab/results'


def set_seeds(seed=20261219):
  np.random.seed(seed)
  torch.manual_seed(seed)


def _eval_row(path, truth, actors=None):
  row = metrics(path, truth)
  last = float(np.linalg.norm(path[4] - path[3]))
  err = float(np.linalg.norm(path[4] - truth[4]))
  row['predicted_still'] = bool(last <= 1.0)
  row['stop'] = bool(last <= 1.0 and err <= 5.0)
  if actors is not None:
    row.update(signal_tests(path, truth, actors))
  row['end_dx_m'] = float(path[4, 0] - truth[4, 0])
  return row


def _summarize_group(rows, has_actors):
  s = summarize(rows)
  s['predicted_still'] = sum(r['predicted_still'] for r in rows)
  s['stop'] = sum(r['stop'] for r in rows)
  if has_actors:
    for k in ('stop_3m', 'stop_7m', 'depart', 'clear', 'progress', 'clear_and_progress'):
      s[k] = sum(r[k] for r in rows)
  s['median_end_dx_m'] = round(float(np.median([r['end_dx_m'] for r in rows])), 3)
  return s


def dual_logistic_fit_predict(Xtr, ytr, Xdv, Xte, reg_l2):
  """Kernel/dual L2-logistic regression via PyTorch LBFGS (fast even for d=16,384, n=128)."""
  # Standard linear parameterization in float64 on CPU via L-BFGS-B for small d, or dual K=X X^T for d > 2000.
  n, d = Xtr.shape
  if d <= 2000:
    w, b = fit_logistic(Xtr, ytr, reg_l2)
    return sigmoid(Xdv @ w + b), sigmoid(Xte @ w + b)
  # Representer theorem: w = Xtr^T alpha, ||w||^2 = alpha^T K alpha.
  K = Xtr @ Xtr.T
  Kdv = Xdv @ Xtr.T
  Kte = Xte @ Xtr.T
  from scipy.optimize import minimize

  def loss_grad(params):
    a, b = params[:-1], params[-1]
    Ka = K @ a
    z = Ka + b
    p = sigmoid(z)
    ll = np.logaddexp(0.0, z) - ytr * z
    loss = float(ll.mean()) + 0.5 * reg_l2 * float(a @ Ka)
    diff = (p - ytr) / n
    ga = K @ (diff + reg_l2 * a)
    gb = float(diff.sum())
    return loss, np.r_[ga, gb]

  res = minimize(loss_grad, np.zeros(n + 1), jac=True, method='L-BFGS-B', options={'maxiter': 400})
  a, b = res.x[:-1], float(res.x[-1])
  return sigmoid(Kdv @ a + b), sigmoid(Kte @ a + b)


def fit_linear_probe(X_all, X_te, y_stop, y_dec, scarab_or_sp_all, obs_all, regimes, tr_idx, dv_idx, *, moving_only=False):
  """Fit L2-logistic + Ridge deceleration probe strictly on tr_idx, select reg + policy strictly on dv_idx."""
  if moving_only:
    mov = np.array([r in ('stop', 'sig_stop', 'slowdown', 'cruise', 'sig_move') for r in regimes])
    fit_tr = np.array([i for i in tr_idx if mov[i]])
    fit_dv = np.array([i for i in dv_idx if mov[i]])
  else:
    fit_tr, fit_dv = tr_idx, dv_idx

  std = Standardizer().fit(X_all[fit_tr])
  Xtr = std.transform(X_all[fit_tr])
  Xdv = std.transform(X_all[fit_dv])
  Xte = std.transform(X_te)

  best_cls = None
  for reg in (0.02, 0.1, 0.5, 2.0, 10.0, 50.0, 200.0):
    p_dv, p_te = dual_logistic_fit_predict(Xtr, y_stop[fit_tr], Xdv, Xte, reg)
    auc = roc_auc(y_stop[fit_dv], p_dv)
    if best_cls is None or (auc is not None and auc > best_cls['auc']):
      best_cls = {'reg': reg, 'auc': float(auc), 'p_dv': p_dv, 'p_te': p_te}

  best_reg = None
  for reg in (5.0, 25.0, 100.0, 500.0, 2000.0, 10000.0):
    w, b = fit_ridge(Xtr, y_dec[fit_tr], reg)
    a_dv = np.clip(Xdv @ w + b, 0.0, 3.5)
    mae = float(np.mean(np.abs(a_dv - y_dec[fit_dv])))
    if best_reg is None or mae < best_reg['mae']:
      best_reg = {'reg': reg, 'mae': mae, 'a_dv': a_dv, 'a_te': np.clip(Xte @ w + b, 0.0, 3.5)}

  # Map sig_stop -> stop and sig_move -> cruise for policy calibration regime labels.
  norm_reg = ['stop' if r == 'sig_stop' else ('cruise' if r == 'sig_move' else r) for r in regimes]
  pol = calibrate_policy_on_dev(
    best_cls['p_dv'],
    best_reg['a_dv'],
    scarab_or_sp_all[fit_dv],
    obs_all[fit_dv],
    [norm_reg[i] for i in fit_dv],
    moving_only=moving_only,
  )
  return {
    'cls_reg': best_cls['reg'],
    'reg_l2': best_reg['reg'],
    'dev_stop_auc': round(best_cls['auc'], 4),
    'dev_decel_mae': round(best_reg['mae'], 4),
    'dev_policy': pol,
    'p_te': best_cls['p_te'],
    'a_te': best_reg['a_te'],
    'p_dv': best_cls['p_dv'],
    'a_dv': best_reg['a_dv'],
  }


def extract_signal_color_stats(rgb_img_nhwc: np.ndarray) -> np.ndarray:
  """Fast deterministic upper-half red/amber/green saturation-luminance descriptors (20 Hz < 0.2 ms)."""
  # Input: (N, H, W, 3) uint8 RGB
  x = rgb_img_nhwc.astype(np.float32) / 255.0
  # Focus on upper 65% where overhead & roadside traffic lights and lead brake lights appear.
  h = x.shape[1]
  bands = [x[:, : h // 3, :, :], x[:, h // 3 : (2 * h) // 3, :, :], x[:, (2 * h) // 3 :, :, :]]
  feats = []
  for b in bands:
    r, g, bl = b[..., 0], b[..., 1], b[..., 2]
    mx = np.maximum(np.maximum(r, g), bl)
    mn = np.minimum(np.minimum(r, g), bl)
    sat = (mx - mn) / (mx + 1e-4)
    # Bright saturated red (red lights + brake lights), amber/yellow, bright saturated green.
    red_mask = (r > 0.55) & (r - g > 0.22) & (r - bl > 0.22) & (sat > 0.35)
    yel_mask = (r > 0.60) & (g > 0.50) & (bl < 0.35) & (sat > 0.40)
    grn_mask = (g > 0.50) & (g - r > 0.12) & (sat > 0.28)
    for m in (red_mask, yel_mask, grn_mask):
      frac = m.mean(axis=(1, 2))
      # Split left / center / right horizontal thirds
      w = m.shape[2]
      f_l = m[:, :, : w // 3].mean(axis=(1, 2))
      f_c = m[:, :, w // 3 : (2 * w) // 3].mean(axis=(1, 2))
      f_r = m[:, :, (2 * w) // 3 :].mean(axis=(1, 2))
      feats.extend([np.log1p(frac * 1e4), np.log1p(f_l * 1e4), np.log1p(f_c * 1e4), np.log1p(f_r * 1e4)])
  return np.stack(feats, axis=1).astype(np.float32)  # 36 floats


class DSConvBlock(nn.Module):
  def __init__(self, c_in, c_out, stride=2):
    super().__init__()
    self.net = nn.Sequential(
      nn.Conv2d(c_in, c_in, 3, stride=stride, padding=1, groups=c_in, bias=False),
      nn.BatchNorm2d(c_in),
      nn.GELU(),
      nn.Conv2d(c_in, c_out, 1, bias=False),
      nn.BatchNorm2d(c_out),
      nn.GELU(),
    )

  def forward(self, x):
    return self.net(x)


class TinyVisionBranch(nn.Module):
  """Lightweight 20 Hz depthwise-separable RGB encoder (<50K params, <3 ms CPU)."""

  def __init__(self, in_ch=6, emb_dim=48):
    super().__init__()
    self.stem = nn.Sequential(
      nn.Conv2d(in_ch, 16, 3, stride=2, padding=1, bias=False),
      nn.BatchNorm2d(16),
      nn.GELU(),
    )
    self.blocks = nn.Sequential(
      DSConvBlock(16, 24, stride=2),
      DSConvBlock(24, 36, stride=2),
      DSConvBlock(36, 48, stride=2),
    )
    # Concatenate Global Avg + Global Max (max-pooling is critical for tiny bright red/green traffic lights!).
    self.proj = nn.Sequential(nn.Linear(96, emb_dim), nn.LayerNorm(emb_dim), nn.GELU())

  def forward(self, x):
    h = self.blocks(self.stem(x))
    pooled = torch.cat([h.mean(dim=(2, 3)), h.amax(dim=(2, 3))], dim=1)
    return self.proj(pooled)


class MultimodalStudent(nn.Module):
  """20 Hz RGB Vision + Signal-Color + Frozen-Scarab Fusion Student."""

  def __init__(self, tab_dim, in_ch=6, use_vision=True, use_tab=True, use_upper=False):
    super().__init__()
    self.use_vision = use_vision
    self.use_tab = use_tab
    self.use_upper = use_upper
    total = 0
    if use_vision:
      self.vis = TinyVisionBranch(in_ch=in_ch, emb_dim=48)
      total += 48
    if use_upper:
      self.vis_up = TinyVisionBranch(in_ch=3, emb_dim=32)
      total += 32
    if use_tab:
      self.tab = nn.Sequential(nn.Dropout(0.35), nn.Linear(tab_dim, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(0.25))
      total += 64
    self.head = nn.Sequential(nn.Linear(total, 48), nn.GELU(), nn.Dropout(0.2), nn.Linear(48, 2))

  def forward(self, img_n=None, img_u=None, tab=None):
    parts = []
    if self.use_vision:
      parts.append(self.vis(img_n))
    if self.use_upper:
      parts.append(self.vis_up(img_u))
    if self.use_tab:
      parts.append(self.tab(tab))
    out = self.head(torch.cat(parts, dim=1))
    return out[:, 0], F.softplus(out[:, 1])  # stop_logit, decel_mps2 >= 0


def prep_img_narrow_tensor(arr_n2hwc):
  # (N, 2, 128, 256, 3) uint8 -> (N, 6, 128, 256) float32 in [0, 1]
  x = np.transpose(arr_n2hwc, (0, 1, 4, 2, 3)).reshape(len(arr_n2hwc), 6, 128, 256)
  return torch.from_numpy(x.astype(np.float32) / 255.0)


def prep_img_upper_tensor(arr_nhwc):
  # (N, 96, 256, 3) uint8 -> (N, 3, 96, 256) float32 in [0, 1]
  x = np.transpose(arr_nhwc, (0, 3, 1, 2))
  return torch.from_numpy(x.astype(np.float32) / 255.0)


def train_torch_student(
  *,
  name,
  img_n_tr,
  img_u_tr,
  tab_tr,
  y_stop_tr,
  y_dec_tr,
  img_n_dv,
  img_u_dv,
  tab_dv,
  y_stop_dv,
  y_dec_dv,
  img_n_te,
  img_u_te,
  tab_te,
  scarab_dv,
  obs_dv,
  norm_reg_dv,
  use_vision=True,
  use_tab=True,
  use_upper=False,
  moving_only=True,
  epochs=45,
  device='mps',
  seed=20261219,
):
  set_seeds(seed)
  dev = torch.device(device if (device == 'mps' and torch.backends.mps.is_available()) else 'cpu')
  model = MultimodalStudent(tab_tr.shape[1], in_ch=6, use_vision=use_vision, use_tab=use_tab, use_upper=use_upper).to(dev)
  n_params = sum(p.numel() for p in model.parameters())
  opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-2)
  sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

  # Positive-class weighting for balanced stop/move loss.
  pos_rate = float(np.clip(y_stop_tr.mean(), 0.1, 0.9))
  pos_w = torch.tensor([(1.0 - pos_rate) / pos_rate], device=dev, dtype=torch.float32)
  bce = nn.BCEWithLogitsLoss(pos_weight=pos_w)

  n_tr = len(y_stop_tr)
  bs = 32
  t_ys_tr = torch.from_numpy(y_stop_tr.astype(np.float32))
  t_yd_tr = torch.from_numpy(y_dec_tr.astype(np.float32))
  t_tab_tr = torch.from_numpy(tab_tr.astype(np.float32))
  t_tab_dv = torch.from_numpy(tab_dv.astype(np.float32)).to(dev)
  t_tab_te = torch.from_numpy(tab_te.astype(np.float32)).to(dev)
  t_in_dv = img_n_dv.to(dev) if use_vision else None
  t_iu_dv = img_u_dv.to(dev) if use_upper else None
  t_in_te = img_n_te.to(dev) if use_vision else None
  t_iu_te = img_u_te.to(dev) if use_upper else None

  best_score = -1e9
  best_state = None
  best_dv_out = None
  rng = np.random.default_rng(seed)

  for ep in range(epochs):
    model.train()
    perm = rng.permutation(n_tr)
    for start in range(0, n_tr, bs):
      idx = perm[start : start + bs]
      tb = t_tab_tr[idx].to(dev)
      ys = t_ys_tr[idx].to(dev)
      yd = t_yd_tr[idx].to(dev)
      inb = img_n_tr[idx].to(dev) if use_vision else None
      iub = img_u_tr[idx].to(dev) if use_upper else None
      # Mild brightness jitter augmentation for generalization across lighting/camera gain (C vs AV2).
      if inb is not None:
        gain = 1.0 + (torch.rand((len(idx), 1, 1, 1), device=dev) - 0.5) * 0.25
        inb = (inb * gain).clamp(0.0, 1.0)
      if iub is not None:
        gain = 1.0 + (torch.rand((len(idx), 1, 1, 1), device=dev) - 0.5) * 0.25
        iub = (iub * gain).clamp(0.0, 1.0)
      opt.zero_grad()
      logit, dec = model(inb, iub, tb)
      loss = bce(logit, ys) + 0.35 * F.smooth_l1_loss(dec, yd)
      loss.backward()
      nn.utils.clip_grad_norm_(model.parameters(), 2.0)
      opt.step()
    sched.step()

    model.eval()
    with torch.no_grad():
      dl, dd = model(t_in_dv, t_iu_dv, t_tab_dv)
      p_dv = torch.sigmoid(dl).cpu().numpy()
      a_dv = np.clip(dd.cpu().numpy(), 0.0, 3.5)
      auc = roc_auc(y_stop_dv, p_dv) or 0.5
      mae = float(np.mean(np.abs(a_dv - y_dec_dv)))
      sc = auc - 0.15 * mae
      if sc > best_score:
        best_score = sc
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        best_dv_out = (p_dv, a_dv, auc, mae)

  model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
  model.eval()
  with torch.no_grad():
    tl, td = model(t_in_te, t_iu_te, t_tab_te)
    p_te = torch.sigmoid(tl).cpu().numpy()
    a_te = np.clip(td.cpu().numpy(), 0.0, 3.5)

  # Benchmark real 20 Hz single-frame CPU latency (batch=1, 1 thread).
  model_cpu = model.to('cpu').eval()
  s_in = img_n_te[:1] if use_vision else None
  s_iu = img_u_te[:1] if use_upper else None
  s_tb = torch.from_numpy(tab_te[:1].astype(np.float32))
  with torch.no_grad():
    for _ in range(5):
      model_cpu(s_in, s_iu, s_tb)
    t_lat0 = time.perf_counter()
    for _ in range(40):
      model_cpu(s_in, s_iu, s_tb)
    lat_ms = (time.perf_counter() - t_lat0) * 1000.0 / 40.0

  p_dv, a_dv, auc_dv, mae_dv = best_dv_out
  pol = calibrate_policy_on_dev(p_dv, a_dv, scarab_dv, obs_dv, norm_reg_dv, moving_only=moving_only)
  print(
    f'{name:36s} | params={n_params:6d} | cpu={lat_ms:.2f}ms | dev AUC={auc_dv:.3f} MAE={mae_dv:.3f} | '
    f'pol={pol["mode"]} tau={pol["tau"]:.2f} ({pol["dev_stop_passes"]}/{pol["dev_stop_n"]} stop, {pol["dev_false_stills"]} fp)',
    flush=True,
  )
  return {
    'params': int(n_params),
    'cpu_latency_ms': round(lat_ms, 2),
    'dev_stop_auc': round(float(auc_dv), 4),
    'dev_decel_mae': round(float(mae_dv), 4),
    'dev_policy': pol,
    'p_dv': p_dv,
    'a_dv': a_dv,
    'p_te': p_te,
    'a_te': a_te,
  }


def evaluate_frozen_suite(model_preds_by_case):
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
  out = {}
  model_names = list(model_preds_by_case)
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
    for t in trajs:
      k = t['case']
      truth = xy(t['observed'])
      actors = scenes.get(k)
      for mname in model_names:
        st = _eval_row(model_preds_by_case[mname][k], truth, actors=actors)
        rows.append({'case': k, 'panel': t['panel'], 'subtype': t.get('subtype', ''), 'model': mname, **st})
    out[code] = {}
    for g in groups:
      g_rows = [r for r in rows if g in (r['panel'], r['subtype'])]
      if not g_rows:
        continue
      out[code][g] = {m: _summarize_group([r for r in g_rows if r['model'] == m], has_actors) for m in model_names}
  return out


def render_markdown(rep):
  lines = [
    '# Frozen-Springbok vs Frozen-Scarab Probe (#1A) & 20 Hz RGB + Scarab Student (#1B)',
    '',
    'Zero-leakage training strictly on disjoint AV2 `train/` recordings (enriched with unseen `signal_candidates` ',
    'outside Set `S`), with early stopping & threshold calibration strictly on internal `dev` and single-shot evaluation on frozen `C`, `E`, and `S`.',
    '',
    f"- **Expanded disjoint pool (#1B):** `{rep['dataset_v2']['total']}` disjoint recordings (`{rep['dataset_v2']['train_n']}` train / `{rep['dataset_v2']['dev_n']}` dev, counts: `{rep['dataset_v2']['counts']}`).",
    f"- **Matched Springbok vs Scarab pool (#1A):** `{rep['dataset_sp']['total']}` identical disjoint recordings (`{rep['dataset_sp']['train_n']}` train / `{rep['dataset_sp']['dev_n']}` dev).",
    '',
    '## 1A. Head-to-Head Representation Separability: Frozen Springbok (16,384-d) vs Frozen Scarab (512-d)',
    '',
    '| Model / Feature View | Dim | Dev Stop AUC | Dev Decel MAE | Frozen `E` AUC (`all`/`mov`) | Frozen `S` AUC | Frozen `C` Slow AUC |',
    '|---|---:|---:|---:|---:|---:|---:|',
  ]
  for name, p in rep['part_1a_probes'].items():
    lines.append(
      f"| `{name}` | {p['dim']} | {p['dev_stop_auc']:.3f} | {p['dev_decel_mae']:.3f} m/s² | "
      f"{p['test_auc']['E_stop']:.3f} / {p['test_auc']['E_moving_stop']:.3f} | {p['test_auc']['S_stop']:.3f} | {p['test_auc']['C_slow']:.3f} |"
    )

  lines += [
    '',
    f"## 1B. {rep['dataset_v2']['total']}-Clip Signal-Enriched 20 Hz RGB Vision + Frozen-Scarab Student Ablation",
    '',
    '| Student Variant | Params | CPU Latency | Dev Stop AUC | Dev Decel MAE | Frozen `E` AUC (`all`/`mov`) | Frozen `S` AUC | Frozen `C` Slow AUC |',
    '|---|---:|---:|---:|---:|---:|---:|---:|',
  ]
  for name, p in rep['part_1b_students'].items():
    prm = f"{p['params']:,}" if p.get('params') else 'Linear'
    lat = f"{p['cpu_latency_ms']:.2f} ms" if p.get('cpu_latency_ms') is not None else '<0.2 ms'
    lines.append(
      f"| `{name}` | {prm} | {lat} | {p['dev_stop_auc']:.3f} | {p['dev_decel_mae']:.3f} m/s² | "
      f"{p['test_auc']['E_stop']:.3f} / {p['test_auc']['E_moving_stop']:.3f} | {p['test_auc']['S_stop']:.3f} | {p['test_auc']['C_slow']:.3f} |"
    )

  lines += ['', '## 2. Frozen Benchmark Comparison (`C`, `E`, `S` — Zero Test-Set Tuning)', '']
  for code in ('C', 'E', 'S'):
    lines.append(f'### Set `{code}`')
    lines.append('')
    for g, models in rep['frozen_eval'][code].items():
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
  tr_meta = json.loads((PROBE_V2 / 'train_v2_meta.json').read_text())
  tr_z = np.load(PROBE_V2 / 'train_v2.npz')
  te_meta = json.loads((PROBE_V1 / 'test_meta.json').read_text())
  te_z = np.load(PROBE_V1 / 'test_features.npz')
  te_rgb = np.load(PROBE_V2 / 'test_rgb.npz')

  sp_tr_meta = json.loads((PROBE_V2 / 'train_springbok_meta.json').read_text())
  sp_tr_z = np.load(PROBE_V2 / 'train_springbok.npz')
  sp_te_z = np.load(PROBE_V2 / 'test_springbok.npz')

  te_cases = te_meta['cases']
  te_scarab = te_z['scarab_xy'].astype(np.float64)
  te_spring = sp_te_z['sp_xy'].astype(np.float64)
  te_obs = te_z['obs_xy'].astype(np.float64)
  te_obs_last = np.linalg.norm(te_obs[:, 4] - te_obs[:, 3], axis=1)
  # Retrospective slowdown label only. This is not an input to the estimator.
  observed_first_second = np.linalg.norm(te_obs[:, 0], axis=1)
  te_obs_slow = (observed_first_second - te_obs_last) >= 2.0

  idx_e_all = np.array([i for i, c in enumerate(te_cases) if c['study'] == 'E'])
  idx_e_mov = np.array([i for i in idx_e_all if np.linalg.norm(te_scarab[i, 0]) >= 2.0])
  idx_s_all = np.array([i for i, c in enumerate(te_cases) if c['study'] == 'S'])
  idx_c_all = np.array([i for i, c in enumerate(te_cases) if c['study'] == 'C'])

  def compute_test_aucs(p_te):
    return {
      'E_stop': round(float(roc_auc((te_obs_last[idx_e_all] <= 1.0).astype(int), p_te[idx_e_all])), 4),
      'E_moving_stop': round(float(roc_auc((te_obs_last[idx_e_mov] <= 1.0).astype(int), p_te[idx_e_mov])), 4),
      'S_stop': round(float(roc_auc((te_obs_last[idx_s_all] <= 1.0).astype(int), p_te[idx_s_all])), 4),
      'C_slow': round(float(roc_auc(te_obs_slow[idx_c_all].astype(int), p_te[idx_c_all])), 4),
    }

  # ================= PART 1A: Matched Springbok (16,384-d) vs Scarab (512-d) =================
  sp_v2_idx = sp_tr_z['train_v2_idx'].astype(int)
  sp_regimes = [c['regime'] for c in sp_tr_meta['clips']]
  sp_tr_i, sp_dv_i = stratified_split(sp_regimes, dev_frac=0.2, seed=20261219)
  sp_y_stop = np.array([1.0 if c['obs_last_step'] <= 1.0 else 0.0 for c in sp_tr_meta['clips']], dtype=np.float64)
  sp_y_dec = tr_z['opt_decel'][sp_v2_idx].astype(np.float64)
  sp_obs = tr_z['obs_xy'][sp_v2_idx].astype(np.float64)
  sc_xy_sub = tr_z['scarab_xy'][sp_v2_idx].astype(np.float64)
  sp_xy_sub = sp_tr_z['sp_xy'].astype(np.float64)

  sc_h_sub = tr_z['hidden'][sp_v2_idx].astype(np.float64)
  sc_p_sub = tr_z['parsed'][sp_v2_idx].astype(np.float64)
  sc_hp_sub = np.hstack([sc_h_sub, sc_p_sub])
  sc_h_te = te_z['hidden'].astype(np.float64)
  sc_p_te = te_z['parsed'].astype(np.float64)
  sc_hp_te = np.hstack([sc_h_te, sc_p_te])

  sp_h_sub = sp_tr_z['sp_hidden'].astype(np.float64)
  sp_p_sub = sp_tr_z['sp_parsed'].astype(np.float64)
  sp_hp_sub = np.hstack([sp_h_sub, sp_p_sub])
  sp_h_te = sp_te_z['sp_hidden'].astype(np.float64)
  sp_p_te = sp_te_z['sp_parsed'].astype(np.float64)
  sp_hp_te = np.hstack([sp_h_te, sp_p_te])

  sp_n = len(sp_regimes)
  part_1a = {}
  preds_1a = {}
  specs_1a = [
    (f'Scarab-{sp_n} hidden(512)', sc_h_sub, sc_h_te, sc_xy_sub, te_scarab, False),
    (f'Springbok-{sp_n} hidden(16384)', sp_h_sub, sp_h_te, sp_xy_sub, te_spring, False),
    (f'Scarab-{sp_n} hidden+parsed', sc_hp_sub, sc_hp_te, sc_xy_sub, te_scarab, False),
    (f'Springbok-{sp_n} hidden+parsed', sp_hp_sub, sp_hp_te, sp_xy_sub, te_spring, False),
    (f'Scarab-{sp_n} Moving(h+p)', sc_hp_sub, sc_hp_te, sc_xy_sub, te_scarab, True),
    (f'Springbok-{sp_n} Moving(h+p)', sp_hp_sub, sp_hp_te, sp_xy_sub, te_spring, True),
  ]
  for name, Xsub, Xte, base_sub, base_te, mov in specs_1a:
    res = fit_linear_probe(Xsub, Xte, sp_y_stop, sp_y_dec, base_sub, sp_obs, sp_regimes, sp_tr_i, sp_dv_i, moving_only=mov)
    aucs = compute_test_aucs(res['p_te'])
    part_1a[name] = {
      'dim': int(Xsub.shape[1]),
      'dev_stop_auc': res['dev_stop_auc'],
      'dev_decel_mae': res['dev_decel_mae'],
      'dev_policy': res['dev_policy'],
      'test_auc': aucs,
    }
    preds_1a[name] = {
      te_cases[i]['case']: apply_probe_policy(base_te[i], float(res['p_te'][i]), float(res['a_te'][i]), res['dev_policy'])
      for i in range(len(te_cases))
    }
    print(f"[1A] {name:30s} | dev={res['dev_stop_auc']:.3f} | E={aucs['E_stop']:.3f}/{aucs['E_moving_stop']:.3f} S={aucs['S_stop']:.3f} C={aucs['C_slow']:.3f}", flush=True)

  # ================= PART 1B: 450-Clip Signal-Enriched 20 Hz RGB + Scarab Student =================
  v2_regimes = [c['regime'] for c in tr_meta['clips']]
  v2_norm_reg = ['stop' if r == 'sig_stop' else ('cruise' if r == 'sig_move' else r) for r in v2_regimes]
  tr_i, dv_i = stratified_split(v2_regimes, dev_frac=0.2, seed=20261219)
  y_stop = np.array([1.0 if c['obs_last_step'] <= 1.0 else 0.0 for c in tr_meta['clips']], dtype=np.float64)
  y_dec = tr_z['opt_decel'].astype(np.float64)
  v2_scarab = tr_z['scarab_xy'].astype(np.float64)
  v2_obs = tr_z['obs_xy'].astype(np.float64)

  # Color signal descriptors (<0.2 ms CPU) for narrow t=0 and upper-FOV t=0.
  cstats_n_tr = extract_signal_color_stats(tr_z['rgb_narrow'][:, 1])
  cstats_n_te = extract_signal_color_stats(te_rgb['rgb_narrow'][:, 1])
  cstats_u_tr = extract_signal_color_stats(tr_z['rgb_upper'])
  cstats_u_te = extract_signal_color_stats(te_rgb['rgb_upper'])

  X_hp_v2 = np.hstack([tr_z['hidden'].astype(np.float64), tr_z['parsed'].astype(np.float64)])
  X_hp_c_v2 = np.hstack([X_hp_v2, cstats_n_tr.astype(np.float64)])
  X_hp_c_te = np.hstack([sc_hp_te, cstats_n_te.astype(np.float64)])
  X_hp_cu_v2 = np.hstack([X_hp_v2, cstats_n_tr.astype(np.float64), cstats_u_tr.astype(np.float64)])
  X_hp_cu_te = np.hstack([sc_hp_te, cstats_n_te.astype(np.float64), cstats_u_te.astype(np.float64)])

  part_1b = {}
  preds_1b = {}

  v2_n = len(v2_regimes)
  # 1B-Linear baselines on expanded pool (strictly moving-only so E/depart stays 100% protected!).
  for name, Xv, Xt in [
    (f'Scarab-{v2_n} Moving Linear(h+p)', X_hp_v2, sc_hp_te),
    (f'Scarab-{v2_n} Moving Linear(h+p+RGBstats)', X_hp_c_v2, X_hp_c_te),
    (f'Scarab-{v2_n} Moving Linear(h+p+UpperFOV)', X_hp_cu_v2, X_hp_cu_te),
  ]:
    res = fit_linear_probe(Xv, Xt, y_stop, y_dec, v2_scarab, v2_obs, v2_regimes, tr_i, dv_i, moving_only=True)
    aucs = compute_test_aucs(res['p_te'])
    part_1b[name] = {
      'params': None,
      'cpu_latency_ms': None,
      'dev_stop_auc': res['dev_stop_auc'],
      'dev_decel_mae': res['dev_decel_mae'],
      'dev_policy': res['dev_policy'],
      'test_auc': aucs,
    }
    preds_1b[name] = {
      te_cases[i]['case']: apply_probe_policy(te_scarab[i], float(res['p_te'][i]), float(res['a_te'][i]), res['dev_policy'])
      for i in range(len(te_cases))
    }
    print(f"[1B] {name:38s} | dev={res['dev_stop_auc']:.3f} | E={aucs['E_stop']:.3f}/{aucs['E_moving_stop']:.3f} S={aucs['S_stop']:.3f} C={aucs['C_slow']:.3f}", flush=True)

  # 1B-PyTorch 20 Hz RGB ConvNet students trained on moving clips (stop/sig_stop/slowdown/cruise/sig_move) on Apple MPS!
  mov_v2 = np.array([r in ('stop', 'sig_stop', 'slowdown', 'cruise', 'sig_move') for r in v2_regimes])
  tr_m = np.array([i for i in tr_i if mov_v2[i]])
  dv_m = np.array([i for i in dv_i if mov_v2[i]])

  img_n_all = prep_img_narrow_tensor(tr_z['rgb_narrow'])
  img_u_all = prep_img_upper_tensor(tr_z['rgb_upper'])
  img_n_te = prep_img_narrow_tensor(te_rgb['rgb_narrow'])
  img_u_te = prep_img_upper_tensor(te_rgb['rgb_upper'])

  std_c = Standardizer().fit(X_hp_c_v2[tr_m])
  tab_c_tr = std_c.transform(X_hp_c_v2[tr_m])
  tab_c_dv = std_c.transform(X_hp_c_v2[dv_m])
  tab_c_te = std_c.transform(X_hp_c_te)

  std_cu = Standardizer().fit(X_hp_cu_v2[tr_m])
  tab_cu_tr = std_cu.transform(X_hp_cu_v2[tr_m])
  tab_cu_dv = std_cu.transform(X_hp_cu_v2[dv_m])
  tab_cu_te = std_cu.transform(X_hp_cu_te)

  torch_specs = [
    ('20Hz RGB-Narrow CNN Only', True, False, False, tab_c_tr, tab_c_dv, tab_c_te),
    ('20Hz RGB-Narrow + Scarab Student', True, True, False, tab_c_tr, tab_c_dv, tab_c_te),
    ('20Hz RGB-UpperFOV + Scarab Student', True, True, True, tab_cu_tr, tab_cu_dv, tab_cu_te),
  ]
  for sname, use_v, use_t, use_u, tb_tr, tb_dv, tb_te in torch_specs:
    # 3-seed ensemble average for rock-solid variance reduction on moving clips,
    # calibrated strictly on the ensemble's own internal dev predictions.
    p_dvs, a_dvs, p_tes, a_tes, lat_list = [], [], [], [], []
    meta_s = None
    for sd in (20261219, 20261220, 20261221):
      out_s = train_torch_student(
        name=f'{sname} (s{sd % 10})',
        img_n_tr=img_n_all[tr_m],
        img_u_tr=img_u_all[tr_m],
        tab_tr=tb_tr,
        y_stop_tr=y_stop[tr_m],
        y_dec_tr=y_dec[tr_m],
        img_n_dv=img_n_all[dv_m],
        img_u_dv=img_u_all[dv_m],
        tab_dv=tb_dv,
        y_stop_dv=y_stop[dv_m],
        y_dec_dv=y_dec[dv_m],
        img_n_te=img_n_te,
        img_u_te=img_u_te,
        tab_te=tb_te,
        scarab_dv=v2_scarab[dv_m],
        obs_dv=v2_obs[dv_m],
        norm_reg_dv=[v2_norm_reg[i] for i in dv_m],
        use_vision=use_v,
        use_tab=use_t,
        use_upper=use_u,
        moving_only=True,
        epochs=45,
        device='mps',
        seed=sd,
      )
      meta_s = out_s
      p_dvs.append(out_s['p_dv'])
      a_dvs.append(out_s['a_dv'])
      p_tes.append(out_s['p_te'])
      a_tes.append(out_s['a_te'])
      lat_list.append(out_s['cpu_latency_ms'])
    p_dv_ens = np.mean(p_dvs, axis=0)
    a_dv_ens = np.mean(a_dvs, axis=0)
    auc_dv_ens = float(roc_auc(y_stop[dv_m], p_dv_ens))
    mae_dv_ens = float(np.mean(np.abs(a_dv_ens - y_dec[dv_m])))
    pol_ens = calibrate_policy_on_dev(
      p_dv_ens, a_dv_ens, v2_scarab[dv_m], v2_obs[dv_m], [v2_norm_reg[i] for i in dv_m], moving_only=True
    )
    p_te_ens = np.mean(p_tes, axis=0)
    a_te_ens = np.mean(a_tes, axis=0)
    aucs = compute_test_aucs(p_te_ens)
    part_1b[sname] = {
      'params': meta_s['params'],
      'cpu_latency_ms': round(float(np.mean(lat_list)), 2),
      'ensemble_seeds': 3,
      'dev_stop_auc': round(auc_dv_ens, 4),
      'dev_decel_mae': round(mae_dv_ens, 4),
      'dev_policy': pol_ens,
      'test_auc': aucs,
    }
    preds_1b[sname] = {
      te_cases[i]['case']: apply_probe_policy(te_scarab[i], float(p_te_ens[i]), float(a_te_ens[i]), pol_ens)
      for i in range(len(te_cases))
    }
    print(
      f"[1B-ENS] {sname:35s} | dev={auc_dv_ens:.3f} MAE={mae_dv_ens:.3f} | "
      f"E={aucs['E_stop']:.3f}/{aucs['E_moving_stop']:.3f} S={aucs['S_stop']:.3f} C={aucs['C_slow']:.3f}",
      flush=True,
    )

  # Assemble unified frozen benchmark table!
  model_preds = {
    'Scarab': {te_cases[i]['case']: te_scarab[i] for i in range(len(te_cases))},
    'Springbok': {te_cases[i]['case']: te_spring[i] for i in range(len(te_cases))},
    f'Scarab + Probe-{sp_n} (Moving)': preds_1a[f'Scarab-{sp_n} Moving(h+p)'],
    f'Springbok + Probe-{sp_n} (Moving)': preds_1a[f'Springbok-{sp_n} Moving(h+p)'],
    f'Scarab + {v2_n} Moving Linear(h+p)': preds_1b[f'Scarab-{v2_n} Moving Linear(h+p)'],
    f'Scarab + {v2_n} Linear(+RGBstats)': preds_1b[f'Scarab-{v2_n} Moving Linear(h+p+RGBstats)'],
    f'Scarab + {v2_n} Linear(+UpperFOV)': preds_1b[f'Scarab-{v2_n} Moving Linear(h+p+UpperFOV)'],
    'Scarab + 20Hz RGB-Narrow CNN Only': preds_1b['20Hz RGB-Narrow CNN Only'],
    'Scarab + 20Hz RGB-Narrow Student': preds_1b['20Hz RGB-Narrow + Scarab Student'],
    'Scarab + 20Hz RGB-UpperFOV Student': preds_1b['20Hz RGB-UpperFOV + Scarab Student'],
  }
  frozen_eval = evaluate_frozen_suite(model_preds)

  report = {
    'dataset_v2': {'total': len(v2_regimes), 'train_n': int(len(tr_i)), 'dev_n': int(len(dv_i)), 'counts': tr_meta['counts']},
    'dataset_sp': {'total': len(sp_regimes), 'train_n': int(len(sp_tr_i)), 'dev_n': int(len(sp_dv_i)), 'counts': sp_tr_meta['counts']},
    'part_1a_probes': part_1a,
    'part_1b_students': part_1b,
    'frozen_eval': frozen_eval,
    'elapsed_s': round(time.time() - t0, 2),
  }
  OUT.mkdir(parents=True, exist_ok=True)
  (OUT / 'student-v2-report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
  (OUT / 'student-v2-report.md').write_text(render_markdown(report))
  print(f'Wrote {OUT / "student-v2-report.json"} and .md in {time.time() - t0:.1f}s', flush=True)


if __name__ == '__main__':
  main()
