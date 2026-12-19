"""Stage 2 closed-loop MetaDrive 0.5.0 DAgger (Rounds 0 -> 3) with real-AV2 co-training & eval25 tracking.

Runs strictly under `work/advance/sim/.venv/bin/python` (MetaDrive 0.5.0 + Panda3D + PyTorch MPS).
Uses strictly disjoint training seeds (`>= 1000`) and evaluates every round on the reused development set `eval25` (`200..224`).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ADV = Path(__file__).resolve().parents[1]
OP_ROOT = ADV / "openpilot"
for p in (ADV, OP_ROOT):
  if str(p) not in sys.path:
    sys.path.insert(0, str(p))

from e2e_planner.causal import cached
from e2e_planner.model import E2EUrbanPlanner, benchmark_latency, count_params
from openpilot.tools.e2e_sim.route import RoadTracks, encode_road, route_tracks
from openpilot.tools.e2e_sim.metrics import summarize_results
from openpilot.tools.e2e_sim.policies import (
  BaseClosedLoopPolicy,
  OracleExpertPolicy,
  PolicyAction,
  _accel_to_throttle_brake,
  _curvature_to_steer_norm,
  encode_bev_tokens,
  encode_route_vec,
)
from openpilot.tools.e2e_sim.runner import _compose_frame, _write_mp4_h264
from openpilot.tools.e2e_sim.scenarios import (
  ScenarioSpec,
  UrbanWorldWrapper,
  build_eval25,
  build_train_specs,
)

PLANNER_DIR = Path(__file__).resolve().parent
CKPT_OFFLINE = PLANNER_DIR / "ckpt_offline_causal.pt"
PROBE_V2 = ADV / "study/probe_v2"
SIM_OUT = ADV / "../../outputs/Drive-Lab/results/sim/causal-retrain"
MEDIA_OUT = ADV / "../../outputs/Drive-Lab/media/causal-retrain"

LIGHT_TO_IDX = {"none": 0, "red": 1, "yellow": 2, "green": 3}
IDX_TO_LIGHT = ("none", "red", "yellow", "green")


def obs_to_img_tensors(obs: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
  """Convert MetaDrive 120° FOV `rgb_wide` & `upper_rgb` arrays to `(3, 64, 128)` & `(3, 48, 128)` uint8 CHW."""
  n_rgb = cv2.resize(obs["rgb_wide"], (128, 64), interpolation=cv2.INTER_AREA)
  u_rgb = cv2.resize(obs["upper_rgb"], (128, 48), interpolation=cv2.INTER_AREA)
  return np.transpose(n_rgb, (2, 0, 1)).astype(np.uint8), np.transpose(u_rgb, (2, 0, 1)).astype(np.uint8)


class E2ENeuralPolicy(BaseClosedLoopPolicy):
  """Pure neural 20 Hz closed-loop policy driven by E2EUrbanPlanner (zero rule/oracle overrides)."""

  def __init__(self, model: E2EUrbanPlanner, name: str = "e2e_dagger", device: str = "cpu", *, geometry: str = "route"):
    super().__init__()
    if geometry not in ("route", "legacy", "kinematic"):
      raise ValueError("unknown track geometry")
    self.geometry = geometry
    self.road = RoadTracks()
    self.name = name
    self.device = torch.device(device)
    self.model = model.to(self.device).eval()
    self._stopped_ticks = 0
    self._cleared_stop = False

  def reset(self, spec) -> None:
    super().reset(spec)
    self.road = RoadTracks()
    self._stopped_ticks = 0
    self._cleared_stop = False

  def step(self, obs: dict[str, Any]) -> PolicyAction:
    # Causal ego-odometry stop-sign latch (mirrors driver stop-then-go; zero oracle state).
    stop_dist = obs["stop_line_dist_m"]
    if obs["stop_required"] and not self._cleared_stop and stop_dist is not None and -1.0 <= stop_dist <= 12.0 and obs["speed"] <= 0.6:
      self._stopped_ticks += 1
      if self._stopped_ticks >= 12:
        self._cleared_stop = True

    img_n_u8, img_u_u8 = obs_to_img_tensors(obs)
    if self.geometry == "kinematic":
      bev_tok, bev_msk = encode_road(*self.road.step(obs))
    else:
      tracks, track_speed = route_tracks(obs) if self.geometry == "route" else (obs["bev_tracks"], obs["speed"])
      bev_tok, bev_msk = encode_bev_tokens(tracks, max_k=12, ego_speed=track_speed)
    route = encode_route_vec(obs, stop_cleared=self._cleared_stop)

    with torch.no_grad():
      t_in = torch.from_numpy(img_n_u8).unsqueeze(0).to(self.device, dtype=torch.float32) / 255.0
      t_iu = torch.from_numpy(img_u_u8).unsqueeze(0).to(self.device, dtype=torch.float32) / 255.0
      t_r = torch.from_numpy(route).unsqueeze(0).to(self.device)
      t_b = torch.from_numpy(bev_tok).unsqueeze(0).to(self.device)
      t_m = torch.from_numpy(bev_msk).unsqueeze(0).to(self.device)
      hb = torch.ones(1, device=self.device)
      hs = torch.zeros(1, device=self.device)
      out = self.model(t_in, t_iu, t_r, bev_tokens=t_b, bev_mask=t_m, has_bev=hb, scarab_hidden=None, has_scarab=hs)
      curv = float(out["curv_left"].item())
      accel = float(out["accel_mps2"].item())
      sig_idx = int(out["signal_logits"].argmax(dim=1).item())
      p_stop = float(torch.sigmoid(out["stop_logit"]).item())
      p_yield = float(torch.sigmoid(out["yield_logit"]).item())

    v = float(obs["speed"])
    steer = self._slew_steer(_curvature_to_steer_norm(curv))
    tb = _accel_to_throttle_brake(accel, v)
    reason = (
      f"nn_{IDX_TO_LIGHT[sig_idx]}"
      if sig_idx in (1, 2)
      else ("nn_yield" if p_yield > 0.5 else ("nn_stop" if p_stop > 0.5 else "nn_drive"))
    )
    return PolicyAction(
      steer, tb, curv, accel, accel < -1.0, {"reason": reason, "p_stop": round(p_stop, 2), "p_yield": round(p_yield, 2)}
    )


def load_real_av2_cotrain() -> dict[str, np.ndarray]:
  """Load real disjoint AV2 frames for sim-to-real co-training regularization."""
  z = np.load(PROBE_V2 / "train_v2.npz")
  meta = json.loads((PROBE_V2 / "train_v2_meta.json").read_text())["clips"]
  regimes = [c["regime"] for c in meta]
  n = len(regimes)
  img_n = np.empty((n, 3, 64, 128), dtype=np.uint8)
  img_u = np.empty((n, 3, 48, 128), dtype=np.uint8)
  rgb_n = z["rgb_narrow"]
  rgb_u = z["rgb_upper"]
  for i in range(n):
    nr = cv2.resize(rgb_n[i, -1], (128, 64), interpolation=cv2.INTER_AREA)
    ur = cv2.resize(rgb_u[i], (128, 48), interpolation=cv2.INTER_AREA)
    img_n[i] = np.transpose(nr, (2, 0, 1))
    img_u[i] = np.transpose(ur, (2, 0, 1))
  v0 = cached("train")
  route = np.zeros((n, 24), dtype=np.float32)
  for j, ds in enumerate((5.0, 15.0, 30.0)):
    route[:, j * 4 + 0] = ds / 30.0
    route[:, j * 4 + 3] = 1.0
  route[:, 12] = 1.0
  route[:, 20] = np.clip(v0 / 15.0, 0.0, 2.5)
  route[:, 21] = np.clip(np.maximum(v0, 10.0) / 15.0, 0.0, 2.5)
  route[:, 22] = 1.5
  y_stop = np.array([1.0 if r in ("stop", "sig_stop", "hold_still") else 0.0 for r in regimes], dtype=np.float32)
  y_dec = np.clip(z["opt_decel"].astype(np.float32), 0.0, 3.5)
  return {"img_n": img_n, "img_u": img_u, "route": route, "y_stop": y_stop, "y_dec": y_dec}


def collect_dagger_rollouts(
  specs: list[ScenarioSpec],
  student: E2ENeuralPolicy,
  beta: float,
  rng: np.random.Generator,
  *,
  world_factory=None,
) -> dict[str, np.ndarray]:
  """Execute mixed policy (prob beta oracle, 1-beta student), always recording oracle labels."""
  expert = OracleExpertPolicy(route_relative=True)
  buf_n, buf_u, buf_b, buf_m, buf_r = [], [], [], [], []
  buf_curv, buf_acc, buf_sig, buf_stop, buf_yld, buf_w = [], [], [], [], [], []

  for sp in specs:
    road = RoadTracks()
    world = world_factory(sp) if world_factory else UrbanWorldWrapper(sp, render_rgb=True, cam_size=(256, 128), single_cam=True)
    try:
      obs = world.reset()
      expert.reset(sp)
      student.reset(sp)
      done = False
      while not done:
        ex_act = expert.step(obs)
        img_n, img_u = obs_to_img_tensors(obs)
        if student.geometry == "kinematic":
          bev_tok, bev_msk = encode_road(*road.step(obs))
        else:
          tracks, track_speed = route_tracks(obs)
          bev_tok, bev_msk = encode_bev_tokens(tracks, max_k=12, ego_speed=track_speed)
        route = encode_route_vec(obs, stop_cleared=expert._cleared_stop)

        sig_id = LIGHT_TO_IDX.get(obs["traffic_light_state"], 0)
        is_stop = 1.0 if ex_act.should_stop else 0.0
        is_yld = 1.0 if str(ex_act.debug.get("reason", "")).startswith("bev_") else 0.0
        # Focused importance weighting: keep rare closing-speed lead/cut-in braking sharp (no green dilution).
        if is_yld > 0.5 and ex_act.accel_mps2 < -0.5:
          weight = 10.0
        elif is_stop > 0.5 or is_yld > 0.5:
          weight = 5.0
        elif abs(ex_act.curvature_left_rad_m) > 0.04 or sig_id in (1, 2) or obs["lat_err_m"] > 0.8:
          weight = 2.5
        else:
          weight = 1.0

        buf_n.append(img_n)
        buf_u.append(img_u)
        buf_b.append(bev_tok)
        buf_m.append(bev_msk)
        buf_r.append(route)
        buf_curv.append(ex_act.curvature_left_rad_m)
        buf_acc.append(ex_act.accel_mps2)
        buf_sig.append(sig_id)
        buf_stop.append(is_stop)
        buf_yld.append(is_yld)
        buf_w.append(weight)

        if beta >= 1.0 or (beta > 0.0 and rng.random() < beta):
          exec_act = ex_act
          if student.geometry == "kinematic":
            student.road.step(obs)
          student._prev_steer = ex_act.steer_norm
          student._stopped_ticks = expert._stopped_ticks
          student._cleared_stop = expert._cleared_stop
        else:
          exec_act = student.step(obs)
        obs, done = world.step(exec_act.steer_norm, exec_act.throttle_brake)
    finally:
      world.close()

  return {
    "img_n": np.asarray(buf_n, dtype=np.uint8),
    "img_u": np.asarray(buf_u, dtype=np.uint8),
    "bev_tok": np.asarray(buf_b, dtype=np.float32),
    "bev_msk": np.asarray(buf_m, dtype=bool),
    "route": np.asarray(buf_r, dtype=np.float32),
    "curv": np.asarray(buf_curv, dtype=np.float32),
    "acc": np.asarray(buf_acc, dtype=np.float32),
    "sig": np.asarray(buf_sig, dtype=np.int64),
    "stop": np.asarray(buf_stop, dtype=np.float32),
    "yld": np.asarray(buf_yld, dtype=np.float32),
    "w": np.asarray(buf_w, dtype=np.float32),
  }


def merge_buffers(bufs: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
  return {k: np.concatenate([b[k] for b in bufs], axis=0) for k in bufs[0]}


def train_round(
  model: E2EUrbanPlanner,
  sim_buf: dict[str, np.ndarray],
  av2_buf: dict[str, np.ndarray],
  *,
  epochs: int,
  lr: float,
  device: torch.device,
  seed: int,
) -> dict[str, float]:
  model.to(device).train()
  opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
  sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
  rng = np.random.default_rng(seed)
  n_sim = len(sim_buf["curv"])
  n_av2 = len(av2_buf["y_stop"])
  bs = 128
  av2_bs = 16
  last_loss = 0.0
  last_sim_loss = 0.0

  for _ep in range(epochs):
    perm = rng.permutation(n_sim)
    ep_tot, ep_sim, steps = 0.0, 0.0, 0
    for st in range(0, n_sim, bs):
      idx = perm[st : st + bs]
      if len(idx) < 4:
        continue
      inb = torch.from_numpy(sim_buf["img_n"][idx]).to(device, dtype=torch.float32) / 255.0
      iub = torch.from_numpy(sim_buf["img_u"][idx]).to(device, dtype=torch.float32) / 255.0
      # Mild photometric jitter preserves color cue ratios while preventing overfitting.
      g = 1.0 + (torch.rand((len(idx), 1, 1, 1), device=device) - 0.5) * 0.22
      inb = (inb * g).clamp(0.0, 1.0)
      iub = (iub * g).clamp(0.0, 1.0)

      bt = torch.from_numpy(sim_buf["bev_tok"][idx]).to(device)
      bm = torch.from_numpy(sim_buf["bev_msk"][idx]).to(device)
      rt = torch.from_numpy(sim_buf["route"][idx]).to(device)
      gt_c = torch.from_numpy(sim_buf["curv"][idx]).to(device)
      gt_a = torch.from_numpy(sim_buf["acc"][idx]).to(device)
      gt_sig = torch.from_numpy(sim_buf["sig"][idx]).to(device)
      gt_stop = torch.from_numpy(sim_buf["stop"][idx]).to(device)
      gt_yld = torch.from_numpy(sim_buf["yld"][idx]).to(device)
      wt = torch.from_numpy(sim_buf["w"][idx]).to(device)
      wt = wt / wt.mean()

      hb = torch.ones(len(idx), device=device)
      hs = torch.zeros(len(idx), device=device)

      out = model(inb, iub, rt, bev_tokens=bt, bev_mask=bm, has_bev=hb, scarab_hidden=None, has_scarab=hs)
      lc = F.smooth_l1_loss(out["curv_left"] * 12.0, gt_c * 12.0, beta=0.25, reduction="none")
      la = F.smooth_l1_loss(out["accel_mps2"], gt_a, beta=0.5, reduction="none")
      under_brake = ((gt_a < -0.5) & (out["accel_mps2"] > gt_a)).float()
      la_asym = la * (1.0 + 1.5 * under_brake)
      lsig = F.cross_entropy(out["signal_logits"], gt_sig, reduction="none")
      lstop = F.binary_cross_entropy_with_logits(out["stop_logit"], gt_stop, reduction="none")
      lyld = F.binary_cross_entropy_with_logits(out["yield_logit"], gt_yld, reduction="none")
      loss_sim = (wt * (1.4 * lc + 1.10 * la_asym + 0.30 * lsig + 0.25 * lstop + 0.30 * lyld)).mean()

      # Small real-AV2 co-training step to keep real-world stop/decel visual features calibrated.
      aidx = rng.integers(0, n_av2, size=av2_bs)
      ain = torch.from_numpy(av2_buf["img_n"][aidx]).to(device, dtype=torch.float32) / 255.0
      aiu = torch.from_numpy(av2_buf["img_u"][aidx]).to(device, dtype=torch.float32) / 255.0
      art = torch.from_numpy(av2_buf["route"][aidx]).to(device)
      ays = torch.from_numpy(av2_buf["y_stop"][aidx]).to(device)
      ayd = torch.from_numpy(av2_buf["y_dec"][aidx]).to(device)
      aout = model(ain, aiu, art, has_bev=torch.zeros(av2_bs, device=device), has_scarab=torch.zeros(av2_bs, device=device))
      loss_av2 = F.binary_cross_entropy_with_logits(aout["stop_logit"], ays) + 0.25 * F.smooth_l1_loss(aout["decel_mps2"], ayd)

      loss = loss_sim + 0.12 * loss_av2
      opt.zero_grad()
      loss.backward()
      nn.utils.clip_grad_norm_(model.parameters(), 2.0)
      opt.step()

      ep_tot += float(loss.item())
      ep_sim += float(loss_sim.item())
      steps += 1
    sched.step()
    last_loss = ep_tot / max(1, steps)
    last_sim_loss = ep_sim / max(1, steps)

  return {"total_loss": round(last_loss, 4), "sim_loss": round(last_sim_loss, 4)}


def eval_e2e_on_eval25(policy: E2ENeuralPolicy, specs: list[ScenarioSpec]) -> list[dict[str, Any]]:
  episodes = []
  for sp in specs:
    world = UrbanWorldWrapper(sp, render_rgb=True, cam_size=(256, 128), single_cam=True)
    lat_accels, accels, step_ms = [], [], []
    try:
      obs = world.reset()
      policy.reset(sp)
      done = False
      while not done:
        t0 = time.perf_counter()
        act = policy.step(obs)
        step_ms.append((time.perf_counter() - t0) * 1000.0)
        accels.append(act.accel_mps2)
        lat_accels.append(obs["speed"] * obs["speed"] * act.curvature_left_rad_m)
        obs, done = world.step(act.steer_norm, act.throttle_brake)
    finally:
      world.close()

    comp = float(np.clip(100.0 * world.prev_s / max(1.0, world.goal_s), 0.0, 100.0))
    timeout = not world.arrived and not world.violations["collision"] and not world.violations["off_road"]
    full_pass = world.arrived and not any(world.violations.values())
    lat_jerk = np.diff(lat_accels) / 0.05 if len(lat_accels) >= 2 else np.zeros(1)
    episodes.append(
      {
        "policy": policy.name,
        "scenario_id": sp.scenario_id,
        "family": sp.family,
        "seed": sp.seed,
        "arrived": bool(world.arrived),
        "full_pass": bool(full_pass),
        "route_completion_pct": round(comp, 1),
        "collision": bool(world.violations["collision"]),
        "red_light_run": bool(world.violations["red_light_run"]),
        "stop_sign_miss": bool(world.violations["stop_sign_miss"]),
        "off_road": bool(world.violations["off_road"]),
        "timeout": bool(timeout),
        "steps": int(world.step_idx),
        "rms_lat_jerk": round(float(np.sqrt(np.mean(lat_jerk * lat_jerk))), 2),
        "min_accel_mps2": round(float(min(accels)) if accels else 0.0, 2),
        "mean_step_ms": round(float(np.mean(step_ms)) if step_ms else 0.0, 2),
      }
    )
  return episodes


def record_demo_video(policy: E2ENeuralPolicy, specs: list[ScenarioSpec], out_mp4: Path, ids=("L00", "Y00", "T00")) -> int:
  spec_map = {s.scenario_id: s for s in specs}
  frames: list[np.ndarray] = []
  for sid in ids:
    sp = spec_map[sid]
    world = UrbanWorldWrapper(sp, render_rgb=True, cam_size=(512, 256), single_cam=False)
    try:
      obs = world.reset()
      policy.reset(sp)
      done = False
      while not done:
        act = policy.step(obs)
        frames.append(_compose_frame(obs, act, f"{policy.name} | {sp.scenario_id} ({sp.family}) | t={obs['t_s']:.1f}s"))
        obs, done = world.step(act.steer_norm, act.throttle_brake)
    finally:
      world.close()
  if frames:
    _write_mp4_h264(frames, out_mp4, fps=20)
  return len(frames)


def render_progression_md(rep: dict) -> str:
  lines = [
    "# Unified 20 Hz E2E Urban Planner — Closed-Loop MetaDrive DAgger Progression (`eval25`)",
    "",
    f"Trained on **{rep['train_scenarios']} strictly disjoint urban scenarios** (`seeds >= 1000`) co-trained with `410` real AV2 frames, ",
    "evaluated closed-loop with **zero oracle/rule overrides** on development `eval25` (`seeds 200..224`).",
    "",
    f"- **Parameters:** `{rep['params']:,}` · **Latency (batch=1):** CPU `{rep['latency']['cpu_ms']:.2f} ms`"
    + (f" · MPS `{rep['latency']['mps_ms']:.2f} ms`" if "mps_ms" in rep["latency"] else ""),
    f"- **Demo MP4:** `{rep['demo_mp4']}` (`{rep['demo_frames']}` frames @ 20 fps, `L04` + `Y00` + `T00`)",
    "",
    "## Overall `eval25` Progression (Baselines vs DAgger R0 -> R3)",
    "",
    "| Policy | Pass | Comp (%) | Col | Red | Stop Miss | Off-Road | Timeout | Step ms |",
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
  ]
  for pname, s in rep["overall"].items():
    lines.append(
      f"| `{pname}` | **{s['full_pass']}/{s['n']} ({s['full_pass_pct']:.1f}%)** | {s['mean_completion_pct']:.1f}% | "
      f"{s['collisions']} | {s['red_light_runs']} | {s['stop_sign_misses']} | {s['off_road']} | {s['timeouts']} | {s['mean_step_ms']:.2f} |"
    )
  lines.extend(
    [
      "",
      "## Per-Family Breakdown (`e2e_dagger_r3` vs Baselines)",
      "",
      "| Family | Policy | Pass | Comp (%) | Col | Red | Stop | Off | Timeout |",
      "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
  )
  fams = ("highway_curve", "signal_intersection", "stop_yield_cross", "urban_route_turns", "cutin_stopped_lead")
  for fam in fams:
    fam_map = rep["by_family"].get(fam, {})
    show = [p for p in ("oracle", "stock_scarab", "hybrid_v1", "e2e_dagger_r0", "e2e_dagger_r3") if p in fam_map]
    for pname in show:
      s = fam_map[pname]
      lines.append(
        f"| `{fam}` | `{pname}` | {s['full_pass']}/{s['n']} | {s['mean_completion_pct']:.1f}% | "
        f"{s['collisions']} | {s['red_light_runs']} | {s['stop_sign_misses']} | {s['off_road']} | {s['timeouts']} |"
      )
  lines.append("")
  return "\n".join(lines)


def main():
  t0 = time.monotonic()
  dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
  eval_specs = build_eval25()
  train_specs = build_train_specs(n_per_family=4, base_seed=1000)
  print(f"Stage 2 DAgger | device={dev} | train={len(train_specs)} disjoint scenarios | eval=eval25 ({len(eval_specs)})", flush=True)

  torch.manual_seed(20261219)
  model = E2EUrbanPlanner()
  if CKPT_OFFLINE.exists():
    ck = torch.load(CKPT_OFFLINE, map_location="cpu", weights_only=True)
    model.load_state_dict(ck["state_dict"])
    print(f"Initialized from {CKPT_OFFLINE} (params={count_params(model):,})", flush=True)
  else:
    raise FileNotFoundError(CKPT_OFFLINE)

  av2_buf = load_real_av2_cotrain()
  rng = np.random.default_rng(20261219)

  round_cfg = [
    (0, 1.00, 28, 1.2e-3),
    (1, 0.25, 22, 7.0e-4),
    (2, 0.10, 22, 4.0e-4),
    (3, 0.00, 24, 2.0e-4),
  ]

  buffers: list[dict[str, np.ndarray]] = []
  all_episodes: list[dict[str, Any]] = []
  round_logs = []

  # Load Track-1 baselines if available for unified comparison table.
  baseline_overall, baseline_by_family = {}, {}
  bl_path = SIM_OUT / "closed-loop-report.json"
  if bl_path.exists():
    bl = json.loads(bl_path.read_text())
    baseline_overall = bl.get("overall", {})
    baseline_by_family = bl.get("by_family", {})

  for r_idx, beta, epochs, lr in round_cfg:
    tr_t = time.monotonic()
    buf_path = PLANNER_DIR / f"causal_buf_dagger_r{r_idx}.npz"
    ckpt_r = PLANNER_DIR / f"causal_ckpt_dagger_r{r_idx}.pt"
    eval_path = PLANNER_DIR / f"causal_eval_dagger_r{r_idx}.json"

    student_cpu = E2ENeuralPolicy(model, name=f"e2e_dagger_r{r_idx}", device="cpu")
    buf = collect_dagger_rollouts(train_specs, student_cpu, beta=beta, rng=rng)
    np.savez_compressed(buf_path, **buf)
    buffers.append(buf)
    merged = merge_buffers(buffers)
    total_f = int(len(merged["curv"]))
    losses = train_round(model, merged, av2_buf, epochs=epochs, lr=lr, device=dev, seed=20261219 + r_idx)
    torch.save(
      {
        "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        "round": r_idx,
        "beta": beta,
        "samples": total_f,
      },
      ckpt_r,
    )
    eval_pol = E2ENeuralPolicy(model, name=f"e2e_dagger_r{r_idx}", device="cpu")
    eps = eval_e2e_on_eval25(eval_pol, eval_specs)
    eval_path.write_text(json.dumps({"losses": losses, "total_frames": total_f, "episodes": eps}, indent=2) + "\n")
    all_episodes.extend(eps)
    sm = summarize_results(eps)["overall"][f"e2e_dagger_r{r_idx}"]
    round_logs.append(
      {
        "round": r_idx,
        "beta": beta,
        "new_frames": int(len(buf["curv"])),
        "total_frames": total_f,
        **losses,
        "eval25": sm,
        "elapsed_s": round(time.monotonic() - tr_t, 1),
      }
    )
    print(
      f"[R{r_idx} beta={beta:.2f}] frames={total_f:5d} loss={losses['sim_loss']:.4f} | "
      f"eval25={sm['full_pass']}/{sm['n']} ({sm['full_pass_pct']:.1f}%) comp={sm['mean_completion_pct']:.1f}% "
      f"col={sm['collisions']} red={sm['red_light_runs']} stp={sm['stop_sign_misses']} off={sm['off_road']} to={sm['timeouts']} ({time.monotonic() - tr_t:.1f}s)",
      flush=True,
    )

  # Benchmark latency and record full-resolution demo of Round-3 student.
  latency = benchmark_latency(model)
  MEDIA_OUT.mkdir(exist_ok=True, parents=True)
  demo_mp4 = MEDIA_OUT / "sim_e2e_dagger_demo.mp4"
  r3_pol = E2ENeuralPolicy(model, name="e2e_dagger_r3", device="cpu")
  demo_frames = record_demo_video(r3_pol, eval_specs, demo_mp4, ids=("L04", "Y00", "T00"))
  print(f"Recorded {demo_mp4} ({demo_frames} frames)", flush=True)

  dag_sum = summarize_results(all_episodes)
  overall = {**baseline_overall, **dag_sum["overall"]}
  fams_all = sorted(set(baseline_by_family) | set(dag_sum["by_family"]))
  by_family = {fam: {**baseline_by_family.get(fam, {}), **dag_sum["by_family"].get(fam, {})} for fam in fams_all}

  rep = {
    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    "elapsed_s": round(time.monotonic() - t0, 1),
    "params": count_params(model),
    "latency": latency,
    "train_scenarios": len(train_specs),
    "rounds": round_logs,
    "demo_mp4": str(demo_mp4),
    "demo_frames": demo_frames,
    "overall": overall,
    "by_family": by_family,
    "episodes": all_episodes,
  }
  SIM_OUT.mkdir(parents=True, exist_ok=True)
  (SIM_OUT / "dagger-progression.json").write_text(json.dumps(rep, indent=2) + "\n")
  (SIM_OUT / "dagger-progression.md").write_text(render_progression_md(rep))
  print(f"Wrote {SIM_OUT / 'dagger-progression.json'} and .md in {rep['elapsed_s']}s", flush=True)


if __name__ == "__main__":
  main()
