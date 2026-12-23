"""Parts of closed-loop training: the neural driving policy, data collection with a teacher, and one training round.

The training runs themselves are in `experiments/`. They use the MetaDrive interpreter, `work/advance/sim/.venv/bin/python`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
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
from e2e_planner.model import E2EUrbanPlanner
from openpilot.tools.e2e_sim.route import RoadTracks, encode_road
from openpilot.tools.e2e_sim.policies import (
  BaseClosedLoopPolicy,
  OracleExpertPolicy,
  PolicyAction,
  _accel_to_throttle_brake,
  _curvature_to_steer_norm,
  encode_route_vec,
)

PLANNER_DIR = Path(__file__).resolve().parent
CKPT_OFFLINE = PLANNER_DIR / "ckpt_offline_causal.pt"
PROBE_V2 = ADV / "study/probe_v2"

LIGHT_TO_IDX = {"none": 0, "red": 1, "yellow": 2, "green": 3}
IDX_TO_LIGHT = ("none", "red", "yellow", "green")


def obs_to_img_tensors(obs: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
  """Convert MetaDrive 120° FOV `rgb_wide` & `upper_rgb` arrays to `(3, 64, 128)` & `(3, 48, 128)` uint8 CHW."""
  n_rgb = cv2.resize(obs["rgb_wide"], (128, 64), interpolation=cv2.INTER_AREA)
  u_rgb = cv2.resize(obs["upper_rgb"], (128, 48), interpolation=cv2.INTER_AREA)
  return np.transpose(n_rgb, (2, 0, 1)).astype(np.uint8), np.transpose(u_rgb, (2, 0, 1)).astype(np.uint8)


def from_route_points(obs: dict[str, Any], spacing: float) -> dict[str, Any]:
  """The same observation with the position on the route rounded to points `spacing` apart, one of them on the stop line."""
  geometry, stop_dist = obs["geometry"], obs["stop_line_dist_m"]
  line = 0.0 if stop_dist is None else obs["ego_s"] + stop_dist

  def near(s):
    return line + spacing * round((s - line) / spacing)

  here, (px, py), heading = near(obs["ego_s"]), obs["pos"], obs["heading"]
  c, s = math.cos(heading), math.sin(heading)
  waypoints = []
  for ahead in (5.0, 15.0, 30.0):
    (x, y), tangent = geometry.sample(near(min(geometry.total, here + ahead)))
    turn = math.atan2(tangent[1], tangent[0]) - heading
    waypoints.append([c * (x - px) + s * (y - py), -s * (x - px) + c * (y - py), math.sin(turn), math.cos(turn)])
  return dict(
    obs, ego_s=here, stop_line_dist_m=None if stop_dist is None else line - here, route_waypoints_ego=np.asarray(waypoints, np.float32),
  )


class E2ENeuralPolicy(BaseClosedLoopPolicy):
  """Pure neural 20 Hz closed-loop policy driven by E2EUrbanPlanner (zero rule/oracle overrides).

  `route_spacing` is for networks that learned from a simulator that measured from route points this far apart.
  They get the same rounding here. With exact distances they stop just past the line.
  """

  def __init__(self, model: E2EUrbanPlanner, name: str = "e2e_dagger", device: str = "cpu", *, route_spacing: float | None = None):
    super().__init__()
    self.route_spacing = route_spacing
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
    if self.route_spacing:
      obs = from_route_points(obs, self.route_spacing)
    # Causal ego-odometry stop-sign latch (mirrors driver stop-then-go; zero oracle state).
    stop_dist = obs["stop_line_dist_m"]
    if obs["stop_required"] and not self._cleared_stop and stop_dist is not None and -1.0 <= stop_dist <= 12.0 and obs["speed"] <= 0.6:
      self._stopped_ticks += 1
      if self._stopped_ticks >= 12:
        self._cleared_stop = True

    img_n_u8, img_u_u8 = obs_to_img_tensors(obs)
    bev_tok, bev_msk = encode_road(*self.road.step(obs))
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
  specs: list,
  student: E2ENeuralPolicy,
  beta: float,
  rng: np.random.Generator,
  *,
  world_factory,
) -> dict[str, np.ndarray]:
  """Execute mixed policy (prob beta oracle, 1-beta student), always recording oracle labels."""
  expert = OracleExpertPolicy()
  buf_n, buf_u, buf_b, buf_m, buf_r = [], [], [], [], []
  buf_curv, buf_acc, buf_sig, buf_stop, buf_yld, buf_w = [], [], [], [], [], []

  for sp in specs:
    road = RoadTracks()
    world = world_factory(sp)
    try:
      obs = world.reset()
      expert.reset(sp)
      student.reset(sp)
      done = False
      while not done:
        ex_act = expert.step(obs)
        img_n, img_u = obs_to_img_tensors(obs)
        bev_tok, bev_msk = encode_road(*road.step(obs))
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
