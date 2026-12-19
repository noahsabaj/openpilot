"""Pluggable 20 Hz closed-loop driving policies for MetaDrive 0.5.0.

Policies share one Forester-matched actuation bridge (wheelbase=2.67 m, bounded accel [-3.5, +2.0] m/s^2).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

from openpilot.selfdrive.modeld.parse_model_outputs import Parser

from .route import RoadTracks, lead_accel
from .camera_rig import detect_signal_color_from_rgb
from .scenarios import DESIRE_TURN_LEFT, DESIRE_TURN_RIGHT

WHEELBASE_M = 2.67
MAX_STEER_DEG = 60.0  # MetaDrive DefaultVehicle.MAX_STEERING

SCARAB_SLICES = {
  'lane_lines': slice(0, 528),
  'lane_lines_prob': slice(528, 536),
  'road_edges': slice(536, 800),
  'meta': slice(800, 855),
  'desire_pred': slice(855, 887),
  'pose': slice(887, 899),
  'wide_from_device_euler': slice(899, 905),
  'road_transform': slice(905, 917),
  'plan': slice(917, 1907),
  'lead': slice(1907, 2051),
  'lead_prob': slice(2051, 2054),
  'desire_state': slice(2054, 2062),
  'action': slice(2062, 2066),
}
SCARAB_HIDDEN_SLICE = slice(2066, 2578)


@dataclass
class PolicyAction:
  steer_norm: float
  throttle_brake: float
  curvature_left_rad_m: float
  accel_mps2: float
  should_stop: bool
  debug: dict[str, Any]


def _wrap(a: float) -> float:
  return (a + math.pi) % (2.0 * math.pi) - math.pi


def _pure_pursuit_curvature(obs: dict[str, Any], lookahead_m: float = 8.5) -> float:
  """Compute signed left-positive curvature (rad/m) tracking the scenario route polyline."""
  route = obs['route']
  route_s = obs['route_s']
  tgt_s = min(float(route_s[-1]), obs['ego_s'] + lookahead_m)
  ix = int(np.argmin(np.abs(route_s - tgt_s)))
  px, py = obs['pos']
  h = obs['heading']
  dx = float(route[ix, 0]) - px
  dy = float(route[ix, 1]) - py
  ex = math.cos(h) * dx + math.sin(h) * dy
  ey = -math.sin(h) * dx + math.cos(h) * dy
  ld2 = max(4.0, ex * ex + ey * ey)
  return float(np.clip(2.0 * ey / ld2, -0.25, 0.25))


def _accel_to_throttle_brake(target_accel: float, speed: float) -> float:
  if target_accel < -0.10:
    return float(np.clip(target_accel / 3.5, -1.0, 0.0))
  return float(np.clip(target_accel / 2.2 + (0.08 if speed > 0.3 else 0.05), 0.0, 1.0))


def _stop_profile_accel(stop_dist_m: float, v: float, *, margin_m: float = 3.0, decel: float = 1.9) -> float:
  """Smooth constant-deceleration stopping profile (eliminates low-speed crawl before stop lines)."""
  if stop_dist_m <= margin_m + 0.5:
    return -3.2
  v_stop = math.sqrt(2.0 * decel * max(0.0, stop_dist_m - margin_m))
  return float(np.clip((v_stop - v) * 1.15, -3.5, 2.0))


def _curvature_to_steer_norm(curv_left_rad_m: float) -> float:
  steer_deg = math.degrees(math.atan(WHEELBASE_M * curv_left_rad_m))
  return float(np.clip(steer_deg / MAX_STEER_DEG, -1.0, 1.0))


def _bev_corridor_target_accel(tracks, ego_speed: float, *, lane_hw: float = 1.65, stop_gap: float = 8.5) -> tuple[float | None, dict | None]:
  """Zero-VLM kinematic forward/crossing corridor TTC governor driven by confirmed `bev.py` tracks."""
  best_accel = None
  best_info = None
  for tr in tracks:
    if not tr.confirmed or tr.hits < 3 or tr.x <= 1.2 or tr.x > 38.0:
      continue
    in_lane = abs(tr.y) <= lane_hw
    crossing = False
    if not in_lane and abs(tr.y) <= 12.0 and (tr.y * tr.vy) < -0.5 and tr.x <= 24.0:
      t_cross = -tr.y / tr.vy
      if 0.0 <= t_cross <= 3.2:
        crossing = True
    if not (in_lane or crossing):
      continue
    lead_v = max(0.0, tr.vx) if in_lane else 0.0
    v_safe = math.sqrt(2.0 * 2.0 * max(0.0, tr.x - stop_gap)) + lead_v
    if v_safe < ego_speed + 0.5 or tr.x <= stop_gap + 1.5:
      req_a = float(np.clip((v_safe - ego_speed) * 1.15, -3.5, 0.5))
      if best_accel is None or req_a < best_accel:
        best_accel = req_a
        best_info = {'track_id': tr.track_id, 'x': round(tr.x, 1), 'y': round(tr.y, 1), 'kind': 'cross' if crossing else 'lead'}
  return best_accel, best_info


class BaseClosedLoopPolicy:
  name = 'base'

  def __init__(self):
    self._prev_steer = 0.0

  def reset(self, spec) -> None:
    self._prev_steer = 0.0

  def _slew_steer(self, target_steer: float, max_delta: float = 0.14) -> float:
    out = float(np.clip(target_steer, self._prev_steer - max_delta, self._prev_steer + max_delta))
    self._prev_steer = out
    return out

  def step(self, obs: dict[str, Any]) -> PolicyAction:
    raise NotImplementedError


class OracleExpertPolicy(BaseClosedLoopPolicy):
  """Privileged pure-pursuit + traffic-light + stop-sign + cross-traffic expert (upper bound & DAgger teacher)."""

  name = 'oracle'

  def __init__(self, *, route_relative=False):
    super().__init__()
    self.route_relative = route_relative
    self.road = RoadTracks()
    self._stopped_ticks = 0
    self._cleared_stop = False

  def reset(self, spec) -> None:
    super().reset(spec)
    self._stopped_ticks = 0
    self._cleared_stop = False
    self.road = RoadTracks()

  def step(self, obs: dict[str, Any]) -> PolicyAction:
    v = obs['speed']
    desire = obs['desire_id']
    lookahead = 6.2 if desire in (DESIRE_TURN_LEFT, DESIRE_TURN_RIGHT) else 9.0
    curv = _pure_pursuit_curvature(obs, lookahead_m=lookahead)
    v_tgt = obs['target_speed_mps']
    if abs(curv) > 0.065 or desire in (DESIRE_TURN_LEFT, DESIRE_TURN_RIGHT):
      v_tgt = min(v_tgt, 6.2)

    stop_dist = obs['stop_line_dist_m']
    must_stop = False
    reason = 'cruise'
    if stop_dist is not None and -0.5 <= stop_dist <= 34.0:
      if obs['traffic_light_state'] in ('red', 'yellow'):
        must_stop = True
        reason = 'signal_' + obs['traffic_light_state']
      elif obs['stop_required'] and not self._cleared_stop:
        if stop_dist <= 12.0 and v <= 0.6:
          self._stopped_ticks += 1
          if self._stopped_ticks >= 12:
            self._cleared_stop = True
        must_stop = not self._cleared_stop
        reason = 'stop_sign'

    accel = float(np.clip((v_tgt - v) * 0.95, -3.2, 2.0))
    if must_stop and stop_dist is not None:
      accel = min(accel, _stop_profile_accel(stop_dist, v))

    if self.route_relative:
      bev_a, bev_info = lead_accel(*self.road.step(obs))
    else:
      bev_a, bev_info = _bev_corridor_target_accel(obs['bev_tracks'], v)
    if bev_a is not None and bev_a < accel:
      accel = bev_a
      reason = f'bev_{bev_info["kind"]}'

    steer = self._slew_steer(_curvature_to_steer_norm(curv))
    return PolicyAction(steer, _accel_to_throttle_brake(accel, v), curv, accel, accel < -1.0, {'reason': reason})


class OpenpilotStockPolicy(BaseClosedLoopPolicy):
  """Real recurrent openpilot 1.0 Scarab (`driving_supercombo.onnx`) running at 20 Hz on live sim cameras."""

  name = 'stock_scarab'

  def __init__(self, model_path: Path | None = None, threads: int = 4):
    super().__init__()
    import onnxruntime as ort

    if model_path is None:
      models_dir = Path(os.environ.get('MODELS', Path(__file__).resolve().parents[6] / 'outputs/EyeSight-lab/models'))
      model_path = models_dir / 'driving_supercombo.onnx'
    o = ort.SessionOptions()
    o.intra_op_num_threads = threads
    o.inter_op_num_threads = 1
    o.log_severity_level = 3
    self.net = ort.InferenceSession(str(model_path), o, providers=['CPUExecutionProvider'])
    self.parser = Parser()
    self.feed: dict[str, np.ndarray] = {}
    self.prev_desire = np.zeros(8, dtype=np.float32)
    self.last_hidden = np.zeros(512, dtype=np.float32)

  def reset(self, spec) -> None:
    super().reset(spec)
    self.feed = {v.name: np.zeros(v.shape, np.float32 if v.type == 'tensor(float)' else np.uint8) for v in self.net.get_inputs()}
    self.feed['traffic_convention'][0, 0] = 1.0  # right-hand traffic
    self.feed['action_t'][0, :] = [0.2, 0.2]
    self.prev_desire = np.zeros(8, dtype=np.float32)
    self.last_hidden = np.zeros(512, dtype=np.float32)

  def _predict_scarab(self, obs: dict[str, Any]) -> tuple[float, float, np.ndarray]:
    self.feed['new_img'] = obs['pair_yuv6']
    des_pulse = np.zeros(8, dtype=np.float32)
    did = int(obs['desire_id'])
    if 1 <= did < 8:
      des_pulse[did] = 1.0
    self.feed['desire'] = np.where(des_pulse - self.prev_desire > 0.99, des_pulse, 0.0).astype(np.float32)
    self.prev_desire = des_pulse

    raw = self.net.run(None, self.feed)
    for out_meta, val in zip(self.net.get_outputs(), raw, strict=True):
      if out_meta.name.startswith('next_'):
        self.feed[out_meta.name[5:]] = val

    out_arr = raw[0]
    self.last_hidden = out_arr[0, SCARAB_HIDDEN_SLICE].astype(np.float32).copy()
    sliced = {k: out_arr[:, sl] for k, sl in SCARAB_SLICES.items()}
    parsed = self.parser.parse_outputs(sliced)
    p = parsed['plan'][0]
    # openpilot plan: +x forward, +y RIGHT -> negate y for MetaDrive LEFT-positive frame.
    # p[10] is ~0.98 s along ModelConstants.T_IDXS; p[6] is ~0.35 s.
    x_fwd = float(p[10, 0])
    y_left = -float(p[10, 1])
    ld2 = max(16.0, x_fwd * x_fwd + y_left * y_left)
    curv_left = float(np.clip(2.0 * y_left / ld2, -0.22, 0.22))
    v_plan = 0.5 * (float(p[6, 3]) + float(p[10, 3]))
    accel = float(np.clip((v_plan - obs['speed']) * 0.65, -3.5, 2.0))
    return curv_left, accel, p[:15, :2]

  def step(self, obs: dict[str, Any]) -> PolicyAction:
    v = obs['speed']
    curv_left, accel, _ = self._predict_scarab(obs)
    steer = self._slew_steer(_curvature_to_steer_norm(curv_left))
    return PolicyAction(steer, _accel_to_throttle_brake(accel, v), curv_left, accel, accel < -1.2, {'reason': 'scarab'})


class HybridAutopilotPolicy(OpenpilotStockPolicy):
  """Scarab + Vision RGB Traffic-Light Governor + Zero-VLM 360° BEV Yield Governor + Route Turn Blend."""

  name = 'hybrid_v1'

  def __init__(self, model_path: Path | None = None, threads: int = 4):
    super().__init__(model_path=model_path, threads=threads)
    self._stopped_ticks = 0
    self._cleared_stop = False
    self._red_persist = 0

  def reset(self, spec) -> None:
    super().reset(spec)
    self._stopped_ticks = 0
    self._cleared_stop = False
    self._red_persist = 0

  def step(self, obs: dict[str, Any]) -> PolicyAction:
    v = obs['speed']
    sc_curv, sc_accel, _ = self._predict_scarab(obs)
    curv = sc_curv
    accel = float(np.clip(min(sc_accel, (obs['target_speed_mps'] - v) * 0.85), -3.5, 2.0))
    reason = 'scarab'

    # 1. Route-conditioned turn blending when Desire is active (fixes highway-prior under-steer on 90° turns).
    desire = obs['desire_id']
    if desire in (DESIRE_TURN_LEFT, DESIRE_TURN_RIGHT):
      pp_curv = _pure_pursuit_curvature(obs, lookahead_m=6.4)
      curv = 0.20 * sc_curv + 0.80 * pp_curv
      accel = min(accel, float(np.clip((6.2 - v) * 0.9, -3.2, 1.5)))
      reason = 'route_turn'
    elif obs['lat_err_m'] > 1.2:
      # Light lane-keep stabilizer if openpilot domain-shifts on Panda3D road textures.
      pp_curv = _pure_pursuit_curvature(obs, lookahead_m=9.5)
      curv = 0.30 * sc_curv + 0.70 * pp_curv
      reason = 'lane_stab'

    # 2. 20 Hz Upper-FOV RGB Traffic-Light detector (vision-only, zero oracle state!) + Stop-sign compliance.
    sig = detect_signal_color_from_rgb(obs['rgb_road'], obs['rgb_wide'])
    is_red_or_yellow = (sig['red'] >= 22.0 and sig['red'] > 1.4 * sig['green']) or (sig['yellow'] >= 28.0 and sig['yellow'] > 1.5 * sig['green'])
    self._red_persist = self._red_persist + 1 if is_red_or_yellow else max(0, self._red_persist - 2)
    stop_dist = obs['stop_line_dist_m']
    if stop_dist is not None and -0.5 <= stop_dist <= 34.0:
      if self._red_persist >= 2:
        accel = min(accel, _stop_profile_accel(stop_dist, v))
        reason = 'rgb_signal_stop'
      elif obs['stop_required'] and not self._cleared_stop:
        if stop_dist <= 12.0 and v <= 0.6:
          self._stopped_ticks += 1
          if self._stopped_ticks >= 12:
            self._cleared_stop = True
        if not self._cleared_stop:
          accel = min(accel, _stop_profile_accel(stop_dist, v))
          reason = 'stop_sign_hold'

    # 3. Zero-VLM 360° BEV Corridor-TTC yield/stop governor.
    bev_a, bev_info = _bev_corridor_target_accel(obs['bev_tracks'], v)
    if bev_a is not None and bev_a < accel:
      accel = bev_a
      reason = f'bev_{bev_info["kind"]}'

    # Keep comfortable speed floor on open straight roads when clear.
    if reason in ('scarab', 'lane_stab') and accel < 0.0 and v < obs['target_speed_mps'] - 1.5 and sc_accel > -1.0:
      accel = float(np.clip((obs['target_speed_mps'] - v) * 0.65, 0.0, 1.5))

    steer = self._slew_steer(_curvature_to_steer_norm(curv))
    return PolicyAction(steer, _accel_to_throttle_brake(accel, v), curv, accel, accel < -1.0, {'reason': reason, 'sig': sig})


def encode_bev_tokens(tracks, max_k: int = 12, ego_speed: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
  """Pack up to `max_k` nearest confirmed 360° BEV tracks into `(max_k, 9)` float32 tokens + bool mask.

  Includes pure-geometry `in_corridor`, `closing_speed`, and bounded `inv_ttc` for lane-specific braking.
  """
  tokens = np.zeros((max_k, 9), dtype=np.float32)
  mask = np.zeros(max_k, dtype=bool)
  confirmed = sorted((t for t in tracks if t.confirmed), key=lambda t: float(t.range_m))[:max_k]
  for i, tr in enumerate(confirmed):
    x = float(tr.x)
    y = float(tr.y)
    vx = float(tr.vx)
    vy = float(tr.vy)
    in_corridor = 1.0 if (x > 1.0 and abs(y) <= 2.0) else 0.0
    closing = max(0.0, float(ego_speed) - vx)
    inv_ttc = min(2.0, closing / max(1.0, x)) if (x > 1.0 and ego_speed > vx) else 0.0
    tokens[i] = (
      x / 45.0,
      y / 10.0,
      vx / 15.0,
      vy / 10.0,
      float(tr.range_m) / 45.0,
      in_corridor,
      closing / 15.0,
      inv_ttc,
      float(min(int(tr.hits), 10)) / 10.0,
    )
    mask[i] = True
  return tokens, mask


def encode_route_vec(obs: dict[str, Any], *, stop_cleared: bool = False) -> np.ndarray:
  """Pack ego-frame route waypoints, 8-way Desire, speed, and stop-line distance (NO oracle light state)."""
  vec = np.zeros(24, dtype=np.float32)
  wps = np.asarray(obs['route_waypoints_ego'], dtype=np.float32).reshape(3, 4)
  wps_scaled = wps.copy()
  wps_scaled[:, 0] /= 30.0
  wps_scaled[:, 1] /= 15.0
  vec[:12] = wps_scaled.reshape(12)
  did = int(obs['desire_id'])
  if 0 <= did < 8:
    vec[12 + did] = 1.0
  stop_dist = obs['stop_line_dist_m']
  sd_norm = 1.5 if stop_dist is None else float(np.clip(stop_dist / 40.0, -0.5, 1.5))
  vec[20] = float(obs['speed']) / 15.0
  vec[21] = float(obs['target_speed_mps']) / 15.0
  vec[22] = sd_norm
  vec[23] = 1.0 if (obs['stop_required'] and not stop_cleared) else 0.0
  return vec


def make_policy(name: str) -> BaseClosedLoopPolicy:
  if name == 'oracle':
    return OracleExpertPolicy()
  if name == 'stock_scarab':
    return OpenpilotStockPolicy()
  if name == 'hybrid_v1':
    return HybridAutopilotPolicy()
  raise ValueError(f'Unknown policy: {name}')
