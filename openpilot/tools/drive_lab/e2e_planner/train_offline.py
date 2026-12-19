"""Stage 1 offline pretraining of E2EUrbanPlanner on 410 disjoint AV2 clips + single-shot sealed C/E/S eval.

Runs strictly under `study/probe/.venv/bin/python` (PyTorch + Apple MPS).
Training, early stopping, and continuous deceleration calibration use
`study/probe_v2/train_v2.npz` (80/20 stratified split). C/E/S are previously inspected regression sets.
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
OP_ROOT = ADV / "openpilot"
for _p in (ADV, OP_ROOT):
  if str(_p) not in sys.path:
    sys.path.insert(0, str(_p))

from e2e_planner.causal import cached, METHOD, checksum
from e2e_planner.model import E2EUrbanPlanner, benchmark_latency, count_params
from openpilot.tools.trajectory_lab.challenge import signal_tests
from openpilot.tools.trajectory_lab.compare import metrics, summarize, xy
from openpilot.tools.trajectory_lab.events import Scene
from study.probe_train import apply_braking, roc_auc, stratified_split

PROBE_V2 = ADV / "study/probe_v2"
PROBE_V1 = ADV / "study/probe"
OUT_DIR = ADV / "../../outputs/Drive-Lab/results"
CKPT_PATH = Path(__file__).resolve().parent / "ckpt_offline_causal.pt"


def resize_batch_nchw(arr_nhwc: np.ndarray, size_hw: tuple[int, int]) -> torch.Tensor:
  x = torch.from_numpy(np.transpose(arr_nhwc, (0, 3, 1, 2)).astype(np.float32) / 255.0)
  if x.shape[2:] != size_hw:
    x = F.interpolate(x, size=size_hw, mode="bilinear", align_corners=False)
  return x


def make_av2_route_vec(v0_arr: np.ndarray) -> np.ndarray:
  vec = np.zeros((len(v0_arr), 24), dtype=np.float32)
  # Forward straight nominal waypoints so route encoder sees realistic speed-aligned priors.
  for j, ds in enumerate((5.0, 15.0, 30.0)):
    vec[:, j * 4 + 0] = ds / 30.0
    vec[:, j * 4 + 3] = 1.0  # cos(0)
  vec[:, 12] = 1.0  # DESIRE_NONE
  vec[:, 20] = np.clip(v0_arr.astype(np.float32) / 15.0, 0.0, 2.5)
  vec[:, 21] = np.clip(np.maximum(v0_arr, 10.0).astype(np.float32) / 15.0, 0.0, 2.5)
  vec[:, 22] = 1.5  # unknown stop line distance
  return vec


def calibrate_continuous_dev(p_dv, a_dv, scarab_dv, obs_dv, norm_reg_dv):
  """Calibrate continuous braking policy strictly on moving dev clips (protects cruise & depart)."""
  mov = np.array([r in ("stop", "slowdown", "cruise") for r in norm_reg_dv])
  stop_mask = np.array([r == "stop" for r in norm_reg_dv])
  nonstop_mask = np.array([r == "cruise" for r in norm_reg_dv])

  best = None
  for mode in ("soft_continuous", "continuous_reg", "blend_reg"):
    taus = np.linspace(0.28, 0.78, 21)
    for tau in taus:
      preds = []
      for i in range(len(p_dv)):
        base = scarab_dv[i]
        v0 = float(np.linalg.norm(base[0]))
        if not mov[i] or v0 < 2.0 or float(p_dv[i]) < tau:
          preds.append(base.copy())
          continue
        p = float(p_dv[i])
        a_hat = float(a_dv[i])
        if mode == "continuous_reg":
          a = float(np.clip(a_hat, 0.6, 2.8))
        elif mode == "blend_reg":
          a = float(np.clip(0.5 * 1.4 + 0.5 * a_hat, 0.8, 2.6))
        else:
          w = float(np.clip((p - tau) / max(1.0 - tau, 0.15), 0.0, 1.0))
          a = float(np.clip(w * max(a_hat, 1.25), 0.0, 2.6))
        preds.append(apply_braking(base, a, hold_still=False))
      preds = np.asarray(preds)
      last = np.linalg.norm(preds[:, 4] - preds[:, 3], axis=1)
      errs = np.linalg.norm(preds[:, 4] - obs_dv[:, 4], axis=1)
      ades = np.linalg.norm(preds - obs_dv, axis=2).mean(axis=1)
      sp = int(((last[stop_mask] <= 1.0) & (errs[stop_mask] <= 5.0)).sum())
      fp = int((last[nonstop_mask] <= 1.0).sum())
      # Also explicitly penalize over-braking moving clips on ADE.
      ade_mov = float(ades[mov].mean())
      score = sp * 2.2 - fp * 6.0 - ade_mov
      cand = {
        "mode": mode,
        "moving_only": True,
        "tau": round(float(tau), 4),
        "dev_stop_passes": sp,
        "dev_stop_n": int(stop_mask.sum()),
        "dev_false_stills": fp,
        "dev_nonstop_n": int(nonstop_mask.sum()),
        "dev_mean_ade_m": round(ade_mov, 3),
        "score": round(float(score), 4),
      }
      if best is None or cand["score"] > best["score"]:
        best = cand
  return best


def apply_continuous_policy(base_xy: np.ndarray, p_stop: float, a_hat: float, cfg: dict) -> np.ndarray:
  v0 = float(np.linalg.norm(base_xy[0]))
  if v0 < 2.0 or p_stop < cfg["tau"]:
    return base_xy.copy()
  mode = cfg["mode"]
  if mode == "continuous_reg":
    a = float(np.clip(a_hat, 0.6, 2.8))
  elif mode == "blend_reg":
    a = float(np.clip(0.5 * 1.4 + 0.5 * a_hat, 0.8, 2.6))
  else:
    w = float(np.clip((p_stop - cfg["tau"]) / max(1.0 - cfg["tau"], 0.15), 0.0, 1.0))
    a = float(np.clip(w * max(a_hat, 1.25), 0.0, 2.6))
  return apply_braking(base_xy, a, hold_still=False)


def _eval_row(path, truth, actors=None):
  row = metrics(path, truth)
  last = float(np.linalg.norm(path[4] - path[3]))
  err = float(np.linalg.norm(path[4] - truth[4]))
  row["predicted_still"] = bool(last <= 1.0)
  row["stop"] = bool(last <= 1.0 and err <= 5.0)
  if actors is not None:
    row.update(signal_tests(path, truth, actors))
  row["end_dx_m"] = float(path[4, 0] - truth[4, 0])
  return row


def _summarize_group(rows, has_actors):
  s = summarize(rows)
  s["predicted_still"] = sum(r["predicted_still"] for r in rows)
  s["stop"] = sum(r["stop"] for r in rows)
  if has_actors:
    for k in ("stop_3m", "stop_7m", "depart", "clear", "progress", "clear_and_progress"):
      s[k] = sum(r[k] for r in rows)
  s["median_end_dx_m"] = round(float(np.median([r["end_dx_m"] for r in rows])), 3)
  return s


def evaluate_frozen_ces(preds_by_model: dict[str, dict[str, np.ndarray]]) -> dict:
  specs = [
    ("C", ADV / "bench/results/trajectories.json", None, None, None, ("fixed", "enriched")),
    (
      "E",
      ADV / "study/results/trajectories.json",
      ADV / "study/selection.json",
      ADV / "study/task/sealed/index.json",
      ADV / "study/raw",
      ("stop", "stopped_car", "red_light", "depart", "green_light", "conflict", "control"),
    ),
    (
      "S",
      ADV / "study/signals/results/trajectories.json",
      ADV / "study/signals/selection.json",
      ADV / "study/signals/task/sealed/index.json",
      ADV / "study/raw",
      ("stop", "red_light", "move", "green_approach"),
    ),
  ]
  out = {}
  model_names = list(preds_by_model)
  for code, traj_p, sel_p, idx_p, raw_dir, groups in specs:
    trajs = json.loads(traj_p.read_text())
    has_actors = sel_p is not None
    scenes = {}
    if has_actors:
      roles = json.loads(sel_p.read_text())
      index = json.loads(idx_p.read_text())
      for t in trajs:
        k = t["case"]
        sc = Scene((raw_dir / roles[k]["record"]).resolve())
        scenes[k] = sc.actors(sc.seconds(index[k]["stamp"]))
    rows = []
    for t in trajs:
      k = t["case"]
      truth = xy(t["observed"])
      actors = scenes.get(k)
      for mn in model_names:
        rows.append(
          {"case": k, "panel": t["panel"], "subtype": t.get("subtype", ""), "model": mn, **_eval_row(preds_by_model[mn][k], truth, actors)}
        )
    out[code] = {}
    for g in groups:
      gr = [r for r in rows if g in (r["panel"], r["subtype"])]
      if gr:
        out[code][g] = {mn: _summarize_group([r for r in gr if r["model"] == mn], has_actors) for mn in model_names}
  return out


def render_markdown(rep: dict) -> str:
  lat = rep["latency"]
  moving = rep["auc_classes"]["E_mov"]
  traffic = rep["auc_classes"]["E_stop_vs_moving_traffic"]
  auc = rep["test_auc"]
  mps = f", {lat['mps_ms']:.2f} ms on MPS" if "mps_ms" in lat else ""
  lines = [
    "# Offline planner with past-only motion",
    "",
    "The model trained on 328 Argoverse 2 recordings. Another 82 recordings supplied the development scores and threshold. "
    "Both crops use the final input exposure. Only preceding poses or a past vehicle speed reading contribute to the motion input.",
    "",
    f"The planner has {rep['params']:,} parameters. Single-frame inference took {lat['cpu_ms']:.2f} ms on CPU{mps}.",
    f"The three-seed ensemble scored {rep['dev_stop_auc']:.4f} stop AUC, {rep['dev_decel_mae']:.3f} m/s² mean absolute deceleration error and {rep['dev_plan_ade_m']:.3f} m average displacement error on development clips.",
    f"At threshold {rep['dev_policy']['tau']:.3f}, the development policy passed {rep['dev_policy']['dev_stop_passes']} of {rep['dev_policy']['dev_stop_n']} stops and recorded {rep['dev_policy']['dev_false_stills']} false standstills in {rep['dev_policy']['dev_nonstop_n']} non-stop cases.",
    "",
    f"The simulator and shadow replay start from the single best development seed in `{rep['checkpoint']}`. The offline tables use the ensemble.",
    "",
    "## Previously inspected regression cases",
    "",
    f"- Stop versus departure AUC was {auc['E_all']:.3f}. The moving-only subset contains {moving['stop']} stops and {moving['other']} other cases, so its AUC is undefined.",
    f"- Stop versus moving control and conflict traffic AUC was {auc['E_stop_vs_moving_traffic']:.3f} on {traffic['stop']} stops and {traffic['other']} other cases.",
    f"- Signal stop versus move AUC was {auc['S']:.3f}.",
    f"- On fixed C clips, AUC for moving at most 2 m between seconds four and five was {auc['C_slow']:.3f}.",
    "",
    "## Scarab paths with and without learned deceleration",
    "",
    "The learned model adjusts the deceleration on an existing Scarab path. The RGB-only row omits Scarab hidden features from the adjustment model while retaining the base path.",
    "",
    "| Set / Group | Model | Stop | Depart | Clear+Prog | Pred Still | ADE (m) | 5 s Err (m) |",
    "|---|---|---:|---:|---:|---:|---:|---:|",
  ]
  for code in ("E", "S", "C"):
    for g, vals in rep["frozen_eval"][code].items():
      for mn in ("stock_scarab", "e2e_offline_av2", "e2e_offline_rgb_only"):
        s = vals[mn]
        lines.append(
          f"| `{code}/{g}` | `{mn}` | {s.get('stop', '—')}/{s['n']} | {s.get('depart', '—')} | "
          f"{s.get('clear_and_progress', '—')} | {s['predicted_still']}/{s['n']} | {s['ade_m']:.2f} | {s['endpoint_m']:.2f} |"
        )
  lines.append("")
  return "\n".join(lines)


def main():
  t0 = time.monotonic()
  z_tr = np.load(PROBE_V2 / "train_v2.npz")
  meta_tr = json.loads((PROBE_V2 / "train_v2_meta.json").read_text())
  clips = meta_tr["clips"]
  regimes = [c["regime"] for c in clips]
  norm_reg = ["stop" if r == "sig_stop" else ("cruise" if r == "sig_move" else r) for r in regimes]
  y_stop = np.array([1.0 if r in ("stop", "sig_stop", "hold_still") else 0.0 for r in regimes], dtype=np.float32)
  y_dec = np.clip(z_tr["opt_decel"].astype(np.float32), 0.0, 3.5)
  hidden_all = z_tr["hidden"].astype(np.float32)
  scarab_all = z_tr["scarab_xy"].astype(np.float32)
  obs_all = z_tr["obs_xy"].astype(np.float32)
  v0_all = cached("train")
  route_all = make_av2_route_vec(v0_all)

  # Downsample real AV2 frames to exact planner input dimensions (narrow 64x128, upper 48x128).
  img_n_all = resize_batch_nchw(z_tr["rgb_narrow"][:, -1], (64, 128))
  img_u_all = resize_batch_nchw(z_tr["rgb_upper"], (48, 128))

  z_te_feat = np.load(PROBE_V1 / "test_features.npz")
  z_te_rgb = np.load(PROBE_V2 / "test_rgb.npz")
  meta_te = json.loads((PROBE_V1 / "test_meta.json").read_text())["cases"]
  hidden_te = z_te_feat["hidden"].astype(np.float32)
  scarab_te = z_te_feat["scarab_xy"].astype(np.float32)
  obs_te = z_te_feat["obs_xy"].astype(np.float32)
  v0_te = cached("test")
  route_te = make_av2_route_vec(v0_te)
  img_n_te = resize_batch_nchw(z_te_rgb["rgb_narrow"][:, -1], (64, 128))
  img_u_te = resize_batch_nchw(z_te_rgb["rgb_upper"], (48, 128))

  tr_idx, dv_idx = stratified_split(regimes, dev_frac=0.2, seed=20261219)
  assert set(tr_idx).isdisjoint(set(dv_idx))

  # Fit Scarab feature standardizer strictly on train split and save alongside checkpoint.
  sc_mean = hidden_all[tr_idx].mean(axis=0)
  sc_std = np.where(hidden_all[tr_idx].std(axis=0) < 1e-5, 1.0, hidden_all[tr_idx].std(axis=0))
  h_all_s = (hidden_all - sc_mean) / sc_std
  h_te_s = (hidden_te - sc_mean) / sc_std

  dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
  print(f"Training E2EUrbanPlanner Stage 1 on {dev} (train={len(tr_idx)}, dev={len(dv_idx)})...", flush=True)

  t_r_all = torch.from_numpy(route_all)
  t_h_all = torch.from_numpy(h_all_s)
  t_ys_all = torch.from_numpy(y_stop)
  t_yd_all = torch.from_numpy(y_dec)
  t_xy_all = torch.from_numpy(obs_all)

  t_in_dv = img_n_all[dv_idx].to(dev)
  t_iu_dv = img_u_all[dv_idx].to(dev)
  t_r_dv = t_r_all[dv_idx].to(dev)
  t_h_dv = t_h_all[dv_idx].to(dev)

  t_in_te = img_n_te.to(dev)
  t_iu_te = img_u_te.to(dev)
  t_r_te = torch.from_numpy(route_te).to(dev)
  t_h_te = torch.from_numpy(h_te_s).to(dev)

  seeds = (20261219, 20261220, 20261221)
  p_dv_list, a_dv_list, xy_dv_list = [], [], []
  p_te_list, a_te_list, p_te_rgb_list, a_te_rgb_list = [], [], [], []
  best_seed_state = None
  best_seed_auc = -1.0

  pos_rate = float(np.clip(y_stop[tr_idx].mean(), 0.1, 0.9))
  pos_w = torch.tensor([(1.0 - pos_rate) / pos_rate], device=dev)
  bce = nn.BCEWithLogitsLoss(pos_weight=pos_w)

  for sd in seeds:
    np.random.seed(sd)
    torch.manual_seed(sd)
    model = E2EUrbanPlanner().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=2e-2)
    epochs = 55
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    rng = np.random.default_rng(sd)
    best_sc = -1e9
    best_st = None
    best_dv = None

    for _ep in range(epochs):
      model.train()
      perm = rng.permutation(tr_idx)
      for st in range(0, len(perm), 32):
        idx = perm[st : st + 32]
        inb = img_n_all[idx].to(dev)
        iub = img_u_all[idx].to(dev)
        rb = t_r_all[idx].to(dev)
        hb = t_h_all[idx].to(dev)
        ys = t_ys_all[idx].to(dev)
        yd = t_yd_all[idx].to(dev)
        xy_gt = t_xy_all[idx].to(dev)

        # Mild photometric jitter + 25% Scarab modality dropout so vision learns independently.
        g1 = 1.0 + (torch.rand((len(idx), 1, 1, 1), device=dev) - 0.5) * 0.30
        g2 = 1.0 + (torch.rand((len(idx), 1, 1, 1), device=dev) - 0.5) * 0.30
        inb = (inb * g1).clamp(0.0, 1.0)
        iub = (iub * g2).clamp(0.0, 1.0)
        hs = (torch.rand(len(idx), device=dev) >= 0.25).float()

        opt.zero_grad()
        out = model(inb, iub, rb, scarab_hidden=hb, has_scarab=hs)
        loss = bce(out["stop_logit"], ys) + 0.35 * F.smooth_l1_loss(out["decel_mps2"], yd) + 0.12 * F.smooth_l1_loss(out["plan_xy"], xy_gt)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
      sched.step()

      model.eval()
      with torch.no_grad():
        od = model(t_in_dv, t_iu_dv, t_r_dv, scarab_hidden=t_h_dv, has_scarab=torch.ones(len(dv_idx), device=dev))
        pd = torch.sigmoid(od["stop_logit"]).cpu().numpy()
        ad = np.clip(od["decel_mps2"].cpu().numpy(), 0.0, 3.5)
        xyd = od["plan_xy"].cpu().numpy()
        auc = roc_auc(y_stop[dv_idx], pd)
        if auc is None:
          raise ValueError("single-class development split")
        mae = float(np.mean(np.abs(ad - y_dec[dv_idx])))
        plan_ade = float(np.linalg.norm(xyd - obs_all[dv_idx], axis=2).mean())
        sc = auc - 0.12 * mae - 0.02 * plan_ade
        if sc > best_sc:
          best_sc = sc
          best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
          best_dv = (pd, ad, xyd, auc, mae, plan_ade)

    model.load_state_dict({k: v.to(dev) for k, v in best_st.items()})
    model.eval()
    with torch.no_grad():
      ot = model(t_in_te, t_iu_te, t_r_te, scarab_hidden=t_h_te, has_scarab=torch.ones(len(meta_te), device=dev))
      pt = torch.sigmoid(ot["stop_logit"]).cpu().numpy()
      at = np.clip(ot["decel_mps2"].cpu().numpy(), 0.0, 3.5)
      ot_r = model(t_in_te, t_iu_te, t_r_te, scarab_hidden=None, has_scarab=torch.zeros(len(meta_te), device=dev))
      pt_r = torch.sigmoid(ot_r["stop_logit"]).cpu().numpy()
      at_r = np.clip(ot_r["decel_mps2"].cpu().numpy(), 0.0, 3.5)

    p_dv_list.append(best_dv[0])
    a_dv_list.append(best_dv[1])
    xy_dv_list.append(best_dv[2])
    p_te_list.append(pt)
    a_te_list.append(at)
    p_te_rgb_list.append(pt_r)
    a_te_rgb_list.append(at_r)
    print(f"  seed={sd} | dev AUC={best_dv[3]:.3f} MAE={best_dv[4]:.3f} planADE={best_dv[5]:.2f}m", flush=True)
    torch.save({"state_dict": best_st, "seed": sd, "motion": METHOD}, CKPT_PATH.with_name(f"causal_seed_{sd}.pt"))
    if best_dv[3] > best_seed_auc:
      best_seed_auc = best_dv[3]
      best_seed_state = best_st

  p_dv = np.mean(p_dv_list, axis=0)
  a_dv = np.mean(a_dv_list, axis=0)
  xy_dv = np.mean(xy_dv_list, axis=0)
  p_te = np.mean(p_te_list, axis=0)
  a_te = np.mean(a_te_list, axis=0)
  p_te_r = np.mean(p_te_rgb_list, axis=0)
  a_te_r = np.mean(a_te_rgb_list, axis=0)

  # Reject invalid predictions.
  assert np.isfinite(p_te).all() and np.isfinite(a_te).all() and np.isfinite(p_dv).all()

  dev_auc = float(roc_auc(y_stop[dv_idx], p_dv))
  dev_mae = float(np.mean(np.abs(a_dv - y_dec[dv_idx])))
  dev_plan_ade = float(np.linalg.norm(xy_dv - obs_all[dv_idx], axis=2).mean())

  pol = calibrate_continuous_dev(p_dv, a_dv, scarab_all[dv_idx], obs_all[dv_idx], [norm_reg[i] for i in dv_idx])
  print(f"Ensemble dev AUC={dev_auc:.3f} MAE={dev_mae:.3f} planADE={dev_plan_ade:.2f}m | policy={pol}", flush=True)

  # Save single best-dev seed checkpoint for Stage-2 MetaDrive DAgger initialization.
  ref_model = E2EUrbanPlanner()
  ref_model.load_state_dict(best_seed_state)
  n_params = count_params(ref_model)
  latency = benchmark_latency(ref_model)
  torch.save(
    {
      "state_dict": best_seed_state,
      "sc_mean": torch.tensor(sc_mean),
      "sc_std": torch.tensor(sc_std),
      "dev_policy": pol,
      "params": n_params,
      "latency": latency,
    },
    CKPT_PATH,
  )

  # Previously inspected regression checks. The development threshold is already fixed.
  def _mask_auc(pred, mask, labels):
    idx = np.flatnonzero(mask)
    if len(np.unique(labels[idx])) < 2:
      return None
    return round(float(roc_auc(labels[idx], pred[idx])), 4)

  e_all_m = np.array([c["study"] == "E" and c["panel"] in ("stop", "depart") for c in meta_te])
  e_all_y = np.array([1 if c["panel"] == "stop" else 0 for c in meta_te])
  e_mov_m = np.array([c["study"] == "E" and c["panel"] in ("stop", "depart") and float(v0_te[i]) >= 2.0 for i, c in enumerate(meta_te)])
  e_mov_y = np.array([1 if c["panel"] == "stop" else 0 for c in meta_te])
  s_m = np.array([c["study"] == "S" and c["panel"] in ("stop", "move") for c in meta_te])
  s_y = np.array([1 if c["panel"] == "stop" else 0 for c in meta_te])
  c_m = np.array([c["study"] == "C" and c["panel"] == "fixed" for c in meta_te])
  c_y = np.array([1 if float(np.linalg.norm(obs_te[i, 4] - obs_te[i, 3])) <= 2.0 else 0 for i in range(len(meta_te))])

  traffic_m = np.array(
    [c["study"] == "E" and c["panel"] in ("stop", "control", "conflict") and float(v0_te[i]) >= 2.0 for i, c in enumerate(meta_te)]
  )
  test_auc = {
    "E_stop_vs_moving_traffic": _mask_auc(p_te, traffic_m, e_all_y),
    "E_all": _mask_auc(p_te, e_all_m, e_all_y),
    "E_mov": _mask_auc(p_te, e_mov_m, e_mov_y),
    "S": _mask_auc(p_te, s_m, s_y),
    "C_slow": _mask_auc(p_te, c_m, c_y),
    "E_mov_rgb_only": _mask_auc(p_te_r, e_mov_m, e_mov_y),
    "S_rgb_only": _mask_auc(p_te_r, s_m, s_y),
  }

  preds = {"stock_scarab": {}, "e2e_offline_av2": {}, "e2e_offline_rgb_only": {}}
  for i, cm in enumerate(meta_te):
    k = cm["case"]
    preds["stock_scarab"][k] = scarab_te[i].copy()
    preds["e2e_offline_av2"][k] = apply_continuous_policy(scarab_te[i], float(p_te[i]), float(a_te[i]), pol)
    preds["e2e_offline_rgb_only"][k] = apply_continuous_policy(scarab_te[i], float(p_te_r[i]), float(a_te_r[i]), pol)

  frozen_eval = evaluate_frozen_ces(preds)
  rep = {
    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    "elapsed_s": round(time.monotonic() - t0, 1),
    "dataset": {"total": len(regimes), "train_n": len(tr_idx), "dev_n": len(dv_idx)},
    "params": n_params,
    "latency": latency,
    "dev_stop_auc": round(dev_auc, 4),
    "dev_decel_mae": round(dev_mae, 4),
    "dev_plan_ade_m": round(dev_plan_ade, 3),
    "dev_policy": pol,
    "test_auc": test_auc,
    "auc_classes": {
      k: {"stop": int((e_all_y[m] == 1).sum()), "other": int((e_all_y[m] == 0).sum())}
      for k, m in [("E_mov", e_mov_m), ("E_stop_vs_moving_traffic", traffic_m)]
    },
    "motion_features": METHOD,
    "rgb_frame": "anchor",
    "checkpoint_sha256": checksum(CKPT_PATH),
    "split": {"train_rows": tr_idx.tolist(), "dev_rows": dv_idx.tolist()},
    "test_role": "Previously seen development data. No model or threshold selection from this run.",
    "test_paths": "Each adapted path uses Scarab geometry with learned deceleration.",
    "checkpoint": CKPT_PATH.name,
    "frozen_eval": frozen_eval,
  }
  OUT_DIR.mkdir(parents=True, exist_ok=True)
  (OUT_DIR / "e2e-offline-report.json").write_text(json.dumps(rep, indent=2) + "\n")
  (OUT_DIR / "e2e-offline-report.md").write_text(render_markdown(rep))
  print(f"Wrote {OUT_DIR / 'e2e-offline-report.json'} and .md in {rep['elapsed_s']}s", flush=True)


if __name__ == "__main__":
  main()
