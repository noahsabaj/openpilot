"""20 Hz closed-loop drivers for MetaDrive 0.5.0, and the inputs of the neural ones.

The neural planners and the reference driver share one conversion from acceleration and curvature to pedals and
steering. It is not exact: a request of -3.5 m/s^2 brakes at 12 m/s^2 at 8 m/s and at 22 m/s^2 at 14 m/s, more than twice
what tires allow, and the car turns 0.71 times as sharply as asked. The networks and the reference driver's stopping
profile are tuned to that, so it stays until all of them are redone. Openpilot has its own exact conversion.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
import hashlib
import math
import os
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

from .route import RoadTracks, lead_accel
from .scenarios import DESIRE_NONE, DESIRE_TURN_LEFT, DESIRE_TURN_RIGHT, DT

WHEELBASE_M = 2.67
MAX_STEER_DEG = 60.0  # MetaDrive DefaultVehicle.MAX_STEERING, though the wheels only turn 40 degrees

MODEL_SHA256 = '962396e7909556af6a9c7bfb7ad6db01a8d2c8da0760379eb71efda004cb3548'
LONG_SMOOTH_S = 0.3  # modeld.LONG_SMOOTH_SECONDS
# Seconds ahead for which the model should give curvature and acceleration.
ACTION_T = (0.2, 0.2 + LONG_SMOOTH_S)
LAUNCH_MPS = 5.0  # taking over at 3 m/s, the model stopped again
# Measured on the MetaDrive car: acceleration at full throttle, deceleration at full brake, and turning against the request.
FULL_THROTTLE, FULL_BRAKE, STEER_GAIN = 3.013, 57.4, 0.71


@dataclass
class PolicyAction:
  steer_norm: float
  throttle_brake: float
  curvature_left_rad_m: float
  accel_mps2: float
  should_stop: bool
  debug: dict[str, Any]


def _pure_pursuit_curvature(obs: dict[str, Any], lookahead_m: float) -> float:
  """Signed left-positive curvature (rad/m) of the arc to the route point `lookahead_m` ahead."""
  (x, y), _ = obs['geometry'].sample(obs['ego_s'] + lookahead_m)
  h = obs['heading']
  dx, dy = x - obs['pos'][0], y - obs['pos'][1]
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


def exact_controls(curv_left_rad_m: float, accel: float) -> tuple[float, float]:
  """Steering and pedal that make the MetaDrive car turn and accelerate as asked."""
  return _curvature_to_steer_norm(curv_left_rad_m / STEER_GAIN), accel / (FULL_THROTTLE if accel >= 0 else FULL_BRAKE)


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

  def __init__(self):
    super().__init__()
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

    bev_a, bev_info = lead_accel(*self.road.step(obs))
    if bev_a is not None and bev_a < accel:
      accel = bev_a
      reason = f'bev_{bev_info["kind"]}'

    steer = self._slew_steer(_curvature_to_steer_norm(curv))
    return PolicyAction(steer, _accel_to_throttle_brake(accel, v), curv, accel, accel < -1.0, {'reason': reason})


class BlindPolicy(OracleExpertPolicy):
  """The reference driver without lights, vehicles or people. It still knows the route and obeys the stop sign.

  A world this driver passes does not test whether anyone looks at the road.
  """

  name = 'blind'

  def step(self, obs: dict[str, Any]) -> PolicyAction:
    return super().step(dict(obs, traffic_light_state='none', bev_tracks=[]))


class OpenpilotStockPolicy(BaseClosedLoopPolicy):
  """The unmodified openpilot 1.0 driving model at 20 Hz, controlled the way openpilot's own modeld does it.

  What it receives:
  - `pair_yuv6`, its two camera views from `openpilot_view.OpenpilotRig`, its own recurrent state and the car's speed;
  - a turn request near a junction. This is its only route information. openpilot itself only requests lane changes,
    but the model accepts turn requests, and without one nobody could expect it to turn;
  - the target speed as its set cruise speed. It never accelerates past that, as in a real car;
  - a launch. Worlds begin at a standstill, where the model waits for its driver to press the pedal. Someone does, once,
    up to LAUNCH_MPS. After any later stop it has to drive on by itself.

  What it does not receive: the stop line, the state of the light, or the simulator's tracks. Nothing in the image marks a
  stop sign, so it cannot know about one. The light is above its view in the last 3 m before the line.

  Its requests are carried out exactly, as openpilot's controllers do in a car.
  """

  name = 'openpilot'

  def __init__(self):
    super().__init__()
    model = Path(os.environ['MODELS'], 'driving_supercombo.onnx').read_bytes()
    if hashlib.sha256(model).hexdigest() != MODEL_SHA256:
      raise ValueError('unexpected openpilot model')
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1  # a thread pool would not survive a fork
    options.log_severity_level = 3
    self.net = ort.InferenceSession(model, options, providers=['CPUExecutionProvider'])
    self.outputs = pickle.loads(base64.b64decode(self.net.get_modelmeta().custom_metadata_map['output_slices']))

  def reset(self, spec) -> None:
    super().reset(spec)
    self.feed = {v.name: np.zeros(v.shape, np.float32 if v.type == 'tensor(float)' else np.uint8) for v in self.net.get_inputs()}
    self.feed['traffic_convention'][0, 0] = 1.0  # right-hand traffic
    self.feed['action_t'][0] = ACTION_T
    self._desire = DESIRE_NONE
    self._curvature = self._accel = 0.0
    self._engaged = False

  def step(self, obs: dict[str, Any]) -> PolicyAction:
    v = obs['speed']
    # The model takes a request as a single pulse on the tick it starts.
    self.feed['desire'][:] = 0.0
    if obs['desire_id'] not in (DESIRE_NONE, self._desire):
      self.feed['desire'][obs['desire_id']] = 1.0
    self._desire = obs['desire_id']
    self.feed['new_img'] = obs['pair_yuv6']
    result = dict(zip((o.name for o in self.net.get_outputs()), self.net.run(None, self.feed), strict=True))
    self.feed.update({name.removeprefix('next_'): value for name, value in result.items() if name.startswith('next_')})

    self.raw = result['outputs'][0]
    lateral, accel = self.raw[self.outputs['action']][:2]
    # As in modeld.get_action_from_model. openpilot counts curvature to the right.
    if v > 0.3:
      self._curvature = -float(lateral) / max(2.5, v) ** 2
    self._accel += (1.0 - math.exp(-DT / LONG_SMOOTH_S)) * (float(accel) - self._accel)
    self._engaged |= v >= LAUNCH_MPS
    accel = self._accel if self._engaged else 2.0
    accel = float(np.clip(min(accel, (obs['target_speed_mps'] - v) * 0.95), -3.5, 2.0))
    steer, pedal = exact_controls(self._curvature, accel)
    return PolicyAction(self._slew_steer(steer), pedal, self._curvature, accel, accel < -1.0, {'reason': 'openpilot'})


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
  policies = {policy.name: policy for policy in (OracleExpertPolicy, BlindPolicy, OpenpilotStockPolicy)}
  return policies[name]()
