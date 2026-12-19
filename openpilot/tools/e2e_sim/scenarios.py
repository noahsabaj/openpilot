"""Deterministic closed-loop urban scenarios for MetaDrive 0.5.0 (20 Hz).

Eval suite (`eval25`): seeds 200..224 across 5 families (5 seeds each).
Training suite (Track-3 DAgger): seeds >= 1000 (strictly disjoint from eval25).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from metadrive.component.sensors.rgb_camera import RGBCamera
from metadrive.component.traffic_light.base_traffic_light import BaseTrafficLight
from metadrive.component.vehicle.vehicle_type import DefaultVehicle
from metadrive.envs.metadrive_env import MetaDriveEnv
from panda3d.core import CardMaker, NodePath

from .route import Route
from .camera_rig import SimBEVBridge, extract_upper_fov_rgb, rgb_to_openpilot_yuv6

# Desire indices matching openpilot/cereal/log.capnp:enum Desire.
DESIRE_NONE = 0
DESIRE_TURN_LEFT = 1
DESIRE_TURN_RIGHT = 2
DESIRE_LC_LEFT = 3
DESIRE_LC_RIGHT = 4

DT = 0.05  # 20 Hz closed-loop control (decision_repeat=5, physics_step=0.01)


@dataclass(frozen=True)
class ScenarioSpec:
  scenario_id: str
  family: str
  seed: int
  map_str: str
  traffic_density: float
  target_speed_mps: float
  max_steps: int = 380  # 19 s at 20 Hz
  turn_cmd: str = 'straight'  # straight | left | right
  red_duration_s: float = 0.0
  start_green_then_red: bool = False
  stop_required: bool = False
  cross_traffic: int = 0
  stopped_lead_dist_m: float | None = None
  cutin_dist_m: float | None = None


def build_eval25() -> list[ScenarioSpec]:
  """25 fixed held-out evaluation scenarios across 5 urban/highway families."""
  specs: list[ScenarioSpec] = []
  # 1. Highway curve baseline (5)
  for i in range(5):
    specs.append(
      ScenarioSpec(
        scenario_id=f'H{i:02d}',
        family='highway_curve',
        seed=200 + i,
        map_str='SCSCS',
        traffic_density=0.10,
        target_speed_mps=13.5,
        max_steps=480,
      )
    )
  # 2. Signalized intersections with red/yellow/green overhead lights (5)
  for i in range(5):
    specs.append(
      ScenarioSpec(
        scenario_id=f'L{i:02d}',
        family='signal_intersection',
        seed=205 + i,
        map_str='SXS',
        traffic_density=0.04,
        target_speed_mps=11.0,
        max_steps=520,
        red_duration_s=5.5 + 0.6 * i,
        start_green_then_red=(i == 4),
        cross_traffic=1 if i % 2 == 0 else 0,
      )
    )
  # 3. Unsignalized stop/yield with perpendicular crossing NPC traffic (5)
  for i in range(5):
    specs.append(
      ScenarioSpec(
        scenario_id=f'Y{i:02d}',
        family='stop_yield_cross',
        seed=210 + i,
        map_str='SXS',
        traffic_density=0.03,
        target_speed_mps=10.5,
        max_steps=540,
        stop_required=True,
        cross_traffic=1 + (i % 2),
      )
    )
  # 4. Route-conditioned 90° urban turns (5)
  turns = ('left', 'right', 'left', 'right', 'left')
  for i, tcmd in enumerate(turns):
    specs.append(
      ScenarioSpec(
        scenario_id=f'T{i:02d}',
        family='urban_route_turns',
        seed=215 + i,
        map_str='SXS' if i < 4 else 'STS',
        traffic_density=0.04,
        target_speed_mps=10.5,
        max_steps=540,
        turn_cmd=tcmd,
      )
    )
  # 5. Stopped lead queue & cut-in conflict mirroring E/stop & E/conflict (5)
  for i in range(5):
    specs.append(
      ScenarioSpec(
        scenario_id=f'K{i:02d}',
        family='cutin_stopped_lead',
        seed=220 + i,
        map_str='SSS',
        traffic_density=0.0,
        target_speed_mps=12.0,
        max_steps=560,
        stopped_lead_dist_m=(40.0 + 4.0 * i) if i < 3 else None,
        cutin_dist_m=(38.0 + 6.0 * (i - 3)) if i >= 3 else None,
      )
    )
  return specs


def build_train_specs(n_per_family: int = 4, base_seed: int = 1000) -> list[ScenarioSpec]:
  """Strictly disjoint training scenarios (seed >= 1000) for Track-3 DAgger."""
  specs: list[ScenarioSpec] = []
  rng = np.random.default_rng(base_seed)
  for i in range(n_per_family):
    s = base_seed + i * 10
    specs.append(ScenarioSpec(f'trH{i}', 'highway_curve', s, 'SCSCS', 0.10, 13.0, 460))
    specs.append(
      ScenarioSpec(
        f'trL{i}',
        'signal_intersection',
        s + 1,
        'SXS',
        0.04,
        11.0,
        420,
        red_duration_s=float(rng.uniform(4.5, 7.5)),
        start_green_then_red=(i % 3 == 2),
        cross_traffic=int(i % 2),
      )
    )
    specs.append(ScenarioSpec(f'trY{i}', 'stop_yield_cross', s + 2, 'SXS', 0.03, 10.5, 420, stop_required=True, cross_traffic=1 + (i % 2)))
    specs.append(
      ScenarioSpec(
        f'trT{i}',
        'urban_route_turns',
        s + 3,
        'SXS',
        0.04,
        10.5,
        380,
        turn_cmd='left' if i % 2 == 0 else 'right',
      )
    )
    specs.append(
      ScenarioSpec(
        f'trK{i}',
        'cutin_stopped_lead',
        s + 4,
        'SSS',
        0.0,
        12.0,
        480,
        stopped_lead_dist_m=float(rng.uniform(34.0, 52.0)) if i % 2 == 0 else None,
        cutin_dist_m=float(rng.uniform(34.0, 48.0)) if i % 2 == 1 else None,
      )
    )
  return specs


def _wrap_angle(a: float) -> float:
  return (a + math.pi) % (2.0 * math.pi) - math.pi


def _sample_lane_pts(lane, step: float = 2.0) -> list[tuple[float, float, float]]:
  pts = []
  n = max(2, int(math.ceil(lane.length / step)) + 1)
  for s in np.linspace(0.0, lane.length, n):
    p = lane.position(float(s), 0.0)
    h = float(lane.heading_theta_at(float(s)))
    pts.append((float(p[0]), float(p[1]), h))
  return pts


def _pick_connector_by_turn(rn, entry_node: str, entry_heading: float, turn_cmd: str):
  """Pick the outgoing intersection connector matching straight / left / right turn angle."""
  nbrs = rn.graph.get(entry_node, {})
  best = None
  best_score = -1e9
  for v, lanes in nbrs.items():
    if not lanes:
      continue
    lane = lanes[0]
    dh = _wrap_angle(float(lane.heading_theta_at(lane.length)) - entry_heading)
    if turn_cmd == 'left':
      score = -abs(dh - math.pi / 2.0)
    elif turn_cmd == 'right':
      score = -abs(dh + math.pi / 2.0)
    else:
      score = -abs(dh)
    if score > best_score:
      best_score = score
      best = (v, lanes)
  return best


def _build_route_waypoints(env: MetaDriveEnv, turn_cmd: str) -> tuple[np.ndarray, float | None, tuple[float, float] | None]:
  """Build a dense (N, 3) [x, y, heading] route polyline from the ego spawn lane through the map."""
  rn = env.current_map.road_network
  ego = env.agent
  cur_lane = ego.navigation.current_lane
  start_idx = cur_lane.index  # (u, v, lane_id)
  u, v, lane_id = start_idx[0], start_idx[1], int(start_idx[2])

  chain = [cur_lane]
  stop_line_s: float | None = None
  stop_line_xy: tuple[float, float] | None = None
  cum_len = cur_lane.length
  visited = {(u, v)}
  cur_u, cur_v = u, v
  turn_used = False

  for _ in range(12):
    nbrs = rn.graph.get(cur_v, {})
    candidates = {nv: nl for nv, nl in nbrs.items() if nl and (cur_v, nv) not in visited and not nv.startswith('-')}
    if not candidates:
      candidates = {nv: nl for nv, nl in nbrs.items() if nl and (cur_v, nv) not in visited and nv != cur_u}
    if not candidates:
      break
    # Detect an intersection fork (> 1 outgoing road).
    if len(candidates) >= 2 and not turn_used:
      entry_h = float(chain[-1].heading_theta_at(chain[-1].length))
      picked = _pick_connector_by_turn(type('_RN', (), {'graph': {cur_v: candidates}})(), cur_v, entry_h, turn_cmd)
      if picked is None:
        break
      nxt_v, lanes = picked
      stop_line_s = cum_len
      sp = chain[-1].position(chain[-1].length, 0.0)
      stop_line_xy = (float(sp[0]), float(sp[1]))
      turn_used = True
    else:
      # Prefer forward-most road continuing along current heading.
      entry_h = float(chain[-1].heading_theta_at(chain[-1].length))
      best_k = min(
        candidates.keys(),
        key=lambda nv: abs(_wrap_angle(float(candidates[nv][0].heading_theta_at(0.0)) - entry_h)),
      )
      nxt_v, lanes = best_k, candidates[best_k]
    chosen_lane = lanes[min(lane_id, len(lanes) - 1)]
    chain.append(chosen_lane)
    cum_len += chosen_lane.length
    visited.add((cur_v, nxt_v))
    cur_u, cur_v = cur_v, nxt_v

  pts: list[tuple[float, float, float]] = []
  for lane in chain:
    seg = _sample_lane_pts(lane, step=2.0)
    if pts:
      seg = seg[1:]
    pts.extend(seg)
  arr = np.asarray(pts, dtype=np.float64)
  return arr, stop_line_s, stop_line_xy


def _make_signal_beacon(engine, pos_xy: tuple[float, float], heading: float) -> dict[str, Any]:
  """Mount a high-contrast emissive overhead light panel directly above the lane so 512x256 RGB clearly resolves R/Y/G."""
  root = NodePath('sim_signal_beacon')
  root.reparentTo(engine.render)
  # Positioned 4.8 m above the stop line facing oncoming ego traffic.
  root.setPos(float(pos_xy[0]), float(pos_xy[1]), 4.6)
  # Panda3D card normal points -Y; align normal back toward oncoming ego (-cos h, -sin h).
  root.setHpr(math.degrees(heading) - 90.0, 0.0, 0.0)

  cm = CardMaker('beacon_housing')
  cm.setFrame(-0.9, 0.9, -0.55, 0.55)
  housing = root.attachNewNode(cm.generate())
  housing.setShaderOff(1)
  housing.setLightOff(1)
  housing.setMaterialOff(1)
  housing.setTextureOff(1)
  housing.setColor(0.08, 0.08, 0.10, 1.0, 1)
  housing.setTwoSided(True)

  bulb_cm = CardMaker('beacon_bulb')
  bulb_cm.setFrame(-0.55, 0.55, -0.40, 0.40)
  bulb_pos = root.attachNewNode(bulb_cm.generate())
  bulb_pos.setPos(0.0, 0.05, 0.0)
  bulb_pos.setShaderOff(1)
  bulb_pos.setLightOff(1)
  bulb_pos.setMaterialOff(1)
  bulb_pos.setTextureOff(1)
  bulb_pos.setTwoSided(True)
  bulb_pos.setColor(1.0, 0.06, 0.04, 1.0, 1)
  bulb_neg = root.attachNewNode(bulb_cm.generate())
  bulb_neg.setPos(0.0, -0.05, 0.0)
  bulb_neg.setShaderOff(1)
  bulb_neg.setLightOff(1)
  bulb_neg.setMaterialOff(1)
  bulb_neg.setTextureOff(1)
  bulb_neg.setTwoSided(True)
  bulb_neg.setColor(1.0, 0.06, 0.04, 1.0, 1)
  return {'root': root, 'bulbs': (bulb_pos, bulb_neg)}


class UrbanWorldWrapper:
  """Wraps MetaDriveEnv into a 20 Hz closed-loop urban benchmark with lights, NPCs, route desires, and BEV."""

  def __init__(self, spec: ScenarioSpec, *, render_rgb: bool = True, cam_size: tuple[int, int] = (512, 256), single_cam: bool = False, rig=None):
    if rig is not None and (not render_rgb or not single_cam):
      raise ValueError('fixed rigs require a front wide stream')
    self.rig = rig
    self.spec = spec
    self.render_rgb = render_rgb
    self.cam_size = cam_size
    self.single_cam = single_cam
    self.env: MetaDriveEnv | None = None
    self.bev = SimBEVBridge(max_range_m=45.0, min_hits=2, max_misses=3, noise_std_m=0.12, seed=spec.seed)
    self.route: np.ndarray = np.zeros((2, 3), dtype=np.float64)
    self.route_s: np.ndarray = np.zeros(2, dtype=np.float64)
    self.stop_line_s: float | None = None
    self.stop_line_xy: tuple[float, float] | None = None
    self.traffic_light: Any = None
    self.beacon: dict[str, Any] | None = None
    self.custom_npcs: list[dict[str, Any]] = []
    # Check ego goal progress (cap highway curves to 200 m so 20 s episodes evaluate cleanly).
    self.goal_s = float(min(self.route_s[-1] - 10.0, 200.0)) if self.spec.family == 'highway_curve' else float(self.route_s[-1] - 10.0)
    self.step_idx = 0
    self.prev_s = 0.0
    self.stopped_at_sign = False
    self.crossed_stop_line = False
    self.violations = {'collision': False, 'red_light_run': False, 'stop_sign_miss': False, 'off_road': False}
    self.arrived = False
    self._cur_light = 'green'

  def reset(self) -> dict[str, Any]:
    self.close()
    cfg = {
      'use_render': False,
      'vehicle_config': {'image_source': 'rgb_wide' if self.single_cam else 'rgb_road', 'show_navi_mark': False, 'show_dest_mark': False},
      'map': self.spec.map_str,
      'traffic_density': self.spec.traffic_density,
      'num_scenarios': 1,
      'start_seed': self.spec.seed,
      'decision_repeat': 5,
      'physics_world_step_size': 0.01,
      'out_of_route_done': False,
      'on_continuous_line_done': False,
      'crash_vehicle_done': False,
      'crash_object_done': False,
      'show_logo': False,
      'show_fps': False,
      'interface_panel': [],
      'preload_models': False,
    }
    if self.render_rgb:
      cfg['image_observation'] = True
      w, h = self.cam_size
      if self.single_cam:
        cfg['sensors'] = {'rgb_wide': (RGBCamera, w, h)}
      else:
        cfg['sensors'] = {'rgb_road': (RGBCamera, w, h), 'rgb_wide': (RGBCamera, w, h)}
    else:
      cfg['image_observation'] = False
    if self.rig is not None:
      self.rig.configure(cfg)
    self.env = MetaDriveEnv(cfg)
    self.env.reset()
    if self.render_rgb:
      if not self.single_cam:
        self.env.engine.sensors['rgb_road'].get_lens().setFov(42)
      self.env.engine.sensors['rgb_wide'].get_lens().setFov(120)
    self.bev.reset(seed=self.spec.seed)

    self.route, self.stop_line_s, self.stop_line_xy = _build_route_waypoints(self.env, self.spec.turn_cmd)
    self.geometry = Route(self.route)
    diffs = np.linalg.norm(np.diff(self.route[:, :2], axis=0), axis=1)
    self.route_s = np.r_[0.0, np.cumsum(diffs)]
    # Cap goal distances so every family finishes cleanly inside its 20 Hz budget.
    if self.stop_line_s is not None:
      self.goal_s = float(min(self.route_s[-1] - 10.0, self.stop_line_s + 70.0))
    else:
      self.goal_s = float(min(self.route_s[-1] - 10.0, 185.0))
    self.step_idx = 0
    self.prev_s = 0.0
    self.stopped_at_sign = False
    self.crossed_stop_line = False
    self.violations = {'collision': False, 'red_light_run': False, 'stop_sign_miss': False, 'off_road': False}
    self.arrived = False
    self.custom_npcs = []
    self.traffic_light = None
    self.beacon = None

    self._setup_lights_and_npcs()
    self._update_light_state(0.0)
    if self.rig is not None:
      self.rig.mount(self.env.engine, self.env.agent)
    return self._make_obs()

  def _setup_lights_and_npcs(self) -> None:
    assert self.env is not None
    ego = self.env.agent
    cur_lane = ego.navigation.current_lane

    # Traffic light at intersection entry (visible BaseTrafficLight + high-contrast overhead beacon).
    if self.spec.red_duration_s > 0.0 and self.stop_line_s is not None and self.stop_line_xy is not None:
      idx = int(np.argmin(np.abs(self.route_s - self.stop_line_s)))
      lh = float(self.route[idx, 2])
      # Place slightly past stop line so ego sees it cleanly overhead when stopped.
      bx = self.stop_line_xy[0] + 6.0 * math.cos(lh)
      by = self.stop_line_xy[1] + 6.0 * math.sin(lh)
      try:
        self.traffic_light = self.env.engine.spawn_object(BaseTrafficLight, lane=cur_lane, position=[bx, by])
      except Exception:
        self.traffic_light = None
      self.beacon = _make_signal_beacon(self.env.engine, (bx, by), lh)

    # Perpendicular crossing NPCs for signal_intersection / stop_yield_cross.
    if self.spec.cross_traffic > 0 and self.stop_line_s is not None and self.stop_line_xy is not None:
      idx = int(np.argmin(np.abs(self.route_s - self.stop_line_s)))
      hx = math.cos(float(self.route[idx, 2]))
      hy = math.sin(float(self.route[idx, 2]))
      lx, ly = -hy, hx  # left unit vector
      cx = self.stop_line_xy[0] + 10.0 * hx
      cy = self.stop_line_xy[1] + 10.0 * hy
      for k in range(self.spec.cross_traffic):
        side = -1.0 if k % 2 == 0 else 1.0
        start_lat = side * (16.0 + 10.0 * k)
        npc_h = float(self.route[idx, 2]) + (-side * math.pi / 2.0)
        npc = self.env.engine.spawn_object(
          DefaultVehicle,
          vehicle_config={'show_navi_mark': False, 'show_dest_mark': False},
          position=(cx + start_lat * lx, cy + start_lat * ly),
          heading=npc_h,
        )
        npc.set_static(True)
        self.custom_npcs.append(
          {
            'obj': npc,
            'kind': 'cross',
            'x': cx + start_lat * lx,
            'y': cy + start_lat * ly,
            'vx': -side * 6.8 * lx,
            'vy': -side * 6.8 * ly,
            'heading': npc_h,
          }
        )

    # Stopped lead vehicle in ego lane (departs cleanly after ego holds behind it or 10 s).
    if self.spec.stopped_lead_dist_m is not None:
      s_tgt = float(np.clip(self.spec.stopped_lead_dist_m, 20.0, self.route_s[-1] - 15.0))
      ix = int(np.argmin(np.abs(self.route_s - s_tgt)))
      lx, ly, lh = float(self.route[ix, 0]), float(self.route[ix, 1]), float(self.route[ix, 2])
      npc = self.env.engine.spawn_object(
        DefaultVehicle,
        vehicle_config={'show_navi_mark': False, 'show_dest_mark': False},
        position=(lx, ly),
        heading=lh,
      )
      npc.set_static(True)
      self.custom_npcs.append(
        {'obj': npc, 'kind': 'stopped', 'x': lx, 'y': ly, 'vx': 0.0, 'vy': 0.0, 'heading': lh, 'cur_s': s_tgt, 'hold_ticks': 0, 'moving': False}
      )

    # Slow adjacent-lane cut-in vehicle.
    if self.spec.cutin_dist_m is not None:
      s_tgt = float(np.clip(self.spec.cutin_dist_m, 20.0, self.route_s[-1] - 25.0))
      ix = int(np.argmin(np.abs(self.route_s - s_tgt)))
      bx, by, bh = float(self.route[ix, 0]), float(self.route[ix, 1]), float(self.route[ix, 2])
      left_x, left_y = -math.sin(bh), math.cos(bh)
      px, py = bx + 3.6 * left_x, by + 3.6 * left_y
      npc = self.env.engine.spawn_object(
        DefaultVehicle,
        vehicle_config={'show_navi_mark': False, 'show_dest_mark': False},
        position=(px, py),
        heading=bh,
      )
      npc.set_static(True)
      self.custom_npcs.append(
        {
          'obj': npc,
          'kind': 'cutin',
          'base_s': s_tgt,
          'cur_s': s_tgt,
          'cur_lat': 3.6,
          'speed': 7.0,
          'trigger_s': s_tgt - 24.0,
          'heading': bh,
        }
      )

  def _update_light_state(self, t_s: float) -> None:
    if self.spec.red_duration_s <= 0.0:
      self._cur_light = 'none'
      return
    if self.spec.start_green_then_red:
      if t_s < 1.8:
        st = 'green'
      elif t_s < 3.0:
        st = 'yellow'
      elif t_s < 3.0 + self.spec.red_duration_s:
        st = 'red'
      else:
        st = 'green'
    else:
      st = 'red' if t_s < self.spec.red_duration_s else 'green'
    self._cur_light = st
    if self.traffic_light is not None:
      if st == 'red':
        self.traffic_light.set_red()
      elif st == 'yellow':
        self.traffic_light.set_yellow()
      else:
        self.traffic_light.set_green()
    if self.beacon is not None:
      color = (1.0, 0.05, 0.04, 1.0) if st == 'red' else ((1.0, 0.85, 0.05, 1.0) if st == 'yellow' else (0.05, 0.95, 0.25, 1.0))
      for b in self.beacon['bulbs']:
        b.setColor(*color, 1)

  def _step_npcs(self, ego_s: float, ego_speed: float) -> None:
    for item in self.custom_npcs:
      npc = item['obj']
      if item['kind'] == 'cross':
        if self.step_idx >= 4:
          item['x'] += item['vx'] * DT
          item['y'] += item['vy'] * DT
          npc.set_position((item['x'], item['y']))
      elif item['kind'] == 'stopped':
        if not item['moving']:
          if item['cur_s'] - ego_s <= 18.0 and ego_speed <= 1.2:
            item['hold_ticks'] += 1
          if item['hold_ticks'] >= 25 or self.step_idx >= 200:
            item['moving'] = True
        if item['moving']:
          item['cur_s'] = min(float(self.route_s[-1] - 5.0), item['cur_s'] + 10.5 * DT)
          ix = int(np.argmin(np.abs(self.route_s - item['cur_s'])))
          bx, by, bh = float(self.route[ix, 0]), float(self.route[ix, 1]), float(self.route[ix, 2])
          item['x'], item['y'] = bx, by
          npc.set_position((bx, by))
          npc.set_heading_theta(bh)
      elif item['kind'] == 'cutin':
        if ego_s >= item['trigger_s'] and item['cur_lat'] > 0.0:
          item['cur_lat'] = max(0.0, item['cur_lat'] - 1.5 * DT)
        item['cur_s'] = min(float(self.route_s[-1] - 6.0), item['cur_s'] + item['speed'] * DT)
        ix = int(np.argmin(np.abs(self.route_s - item['cur_s'])))
        bx, by, bh = float(self.route[ix, 0]), float(self.route[ix, 1]), float(self.route[ix, 2])
        lx, ly = -math.sin(bh), math.cos(bh)
        npc.set_position((bx + item['cur_lat'] * lx, by + item['cur_lat'] * ly))
        npc.set_heading_theta(bh)

  def _ego_progress(self, pos: tuple[float, float]) -> tuple[float, float]:
    dists = np.hypot(self.route[:, 0] - pos[0], self.route[:, 1] - pos[1])
    ix = int(np.argmin(dists))
    return float(self.route_s[ix]), float(dists[ix])

  def _route_features_ego(self, pos: tuple[float, float], heading: float, ego_s: float) -> tuple[np.ndarray, int]:
    c, s = math.cos(heading), math.sin(heading)
    wps = []
    headings = []
    for ds in (5.0, 15.0, 30.0):
      tgt_s = min(float(self.route_s[-1]), ego_s + ds)
      ix = int(np.argmin(np.abs(self.route_s - tgt_s)))
      dx = float(self.route[ix, 0]) - pos[0]
      dy = float(self.route[ix, 1]) - pos[1]
      dh = _wrap_angle(float(self.route[ix, 2]) - heading)
      wps.append([c * dx + s * dy, -s * dx + c * dy, math.sin(dh), math.cos(dh)])
      headings.append(dh)
    desire = DESIRE_NONE
    if self.spec.turn_cmd == 'left' and self.stop_line_s is not None and -12.0 <= self.stop_line_s - ego_s <= 28.0:
      desire = DESIRE_TURN_LEFT
    elif self.spec.turn_cmd == 'right' and self.stop_line_s is not None and -12.0 <= self.stop_line_s - ego_s <= 28.0:
      desire = DESIRE_TURN_RIGHT
    return np.asarray(wps, dtype=np.float32), desire

  def _collect_actors(self) -> list[dict[str, Any]]:
    assert self.env is not None
    ego = self.env.agent
    actors = []
    seen = {ego.id}
    for v in self.env.engine.traffic_manager.vehicles:
      if v.id in seen:
        continue
      seen.add(v.id)
      actors.append({'x': float(v.position[0]), 'y': float(v.position[1]), 'tag': 'vehicle', 'label': 'car', 'confidence': 0.92})
    for item in self.custom_npcs:
      obj = item['obj']
      if obj.id in seen:
        continue
      seen.add(obj.id)
      actors.append({'x': float(obj.position[0]), 'y': float(obj.position[1]), 'tag': 'vehicle', 'label': 'car', 'confidence': 0.95})
    return actors

  def _make_obs(self) -> dict[str, Any]:
    assert self.env is not None
    ego = self.env.agent
    pos = (float(ego.position[0]), float(ego.position[1]))
    heading = float(ego.heading_theta)
    speed = float(ego.speed)
    ego_s, lat_err = self._ego_progress(pos)
    self.prev_s = max(self.prev_s, ego_s)

    if self.render_rgb:
      # MetaDrive 0.5.0 RGBCamera.perceive(to_float=False) returns BGR; convert to true RGB.
      if self.rig is not None:
        wide_u8 = self.rig.capture(self.step_idx)
        road_u8 = wide_u8
        upper_rgb = extract_upper_fov_rgb(wide_u8)
        pair_yuv6 = None
      elif self.single_cam:
        wide = self.env.engine.sensors['rgb_wide'].perceive(
          to_float=False, new_parent_node=ego.origin, position=[0.0, 0.0, 1.22], hpr=[0.0, 0.0, 0.0]
        )
        wide_u8 = np.ascontiguousarray(wide[..., ::-1], dtype=np.uint8)
        road_u8 = wide_u8
        pair_yuv6 = np.zeros((2, 6, 128, 256), dtype=np.uint8)
        upper_rgb = extract_upper_fov_rgb(wide_u8)
      else:
        road = self.env.engine.sensors['rgb_road'].perceive(
          to_float=False, new_parent_node=ego.origin, position=[0.0, 0.0, 1.22], hpr=[0.0, 0.0, 0.0]
        )
        wide = self.env.engine.sensors['rgb_wide'].perceive(
          to_float=False, new_parent_node=ego.origin, position=[0.0, 0.0, 1.22], hpr=[0.0, 0.0, 0.0]
        )
        road_u8 = np.ascontiguousarray(road[..., ::-1], dtype=np.uint8)
        wide_u8 = np.ascontiguousarray(wide[..., ::-1], dtype=np.uint8)
        pair_yuv6 = np.stack([rgb_to_openpilot_yuv6(road_u8), rgb_to_openpilot_yuv6(wide_u8)], axis=0)
        upper_rgb = extract_upper_fov_rgb(wide_u8)
    else:
      road_u8 = np.zeros((self.cam_size[1], self.cam_size[0], 3), dtype=np.uint8)
      wide_u8 = road_u8
      pair_yuv6 = np.zeros((2, 6, 128, 256), dtype=np.uint8)
      upper_rgb = np.zeros((96, 256, 3), dtype=np.uint8)

    ts_ns = int(self.step_idx * DT * 1e9)
    if self.rig is not None and self.rig.perception is not None:
      bev_tracks, bev_alerts = self.rig.track(ts_ns, pos, heading, speed)
    else:
      bev_tracks, bev_alerts = self.bev.step(ts_ns, pos, heading, speed, self._collect_actors())
    wps_ego, desire = self._route_features_ego(pos, heading, ego_s)
    stop_dist = None if self.stop_line_s is None else float(self.stop_line_s - ego_s)

    return {
      't_s': self.step_idx * DT,
      'step': self.step_idx,
      'pos': pos,
      'heading': heading,
      'speed': speed,
      'steering_norm': float(ego.steering),
      'ego_s': ego_s,
      'lat_err_m': lat_err,
      'route_len_m': float(self.route_s[-1]),
      'geometry': self.geometry,
      'route': self.route,
      'route_s': self.route_s,
      'rgb_road': road_u8,
      'rgb_wide': wide_u8,
      'pair_yuv6': pair_yuv6,
      'upper_rgb': upper_rgb,
      'bev_tracks': bev_tracks,
      'bev_alerts': bev_alerts,
      'route_waypoints_ego': wps_ego,
      'desire_id': desire,
      'stop_line_dist_m': stop_dist,
      'stop_required': self.spec.stop_required,
      'traffic_light_state': self._cur_light,
      'target_speed_mps': self.spec.target_speed_mps,
    }

  def step(self, steer_norm: float, throttle_brake: float) -> tuple[dict[str, Any], bool]:
    assert self.env is not None
    self.step_idx += 1
    self._update_light_state(self.step_idx * DT)
    ego_s_before, _ = self._ego_progress((float(self.env.agent.position[0]), float(self.env.agent.position[1])))
    self._step_npcs(ego_s_before, float(self.env.agent.speed))

    action = [float(np.clip(steer_norm, -1.0, 1.0)), float(np.clip(throttle_brake, -1.0, 1.0))]
    _, _, _, _, info = self.env.step(action)
    ego = self.env.agent
    pos = (float(ego.position[0]), float(ego.position[1]))
    speed = float(ego.speed)
    ego_s, lat_err = self._ego_progress(pos)

    # Check violations.
    if info.get('crash_human') or info.get('crash_vehicle') or info.get('crash_object') or getattr(ego, 'crash_vehicle', False):
      self.violations['collision'] = True
    # Also direct proximity check against custom static/kinematic NPCs (handles Panda3D static overlap edge cases).
    for item in self.custom_npcs:
      if item['kind'] == 'pedestrian':
        continue  # ChallengeWorld tests the oriented footprint and pedestrian radius.
      ox, oy = float(item['obj'].position[0]), float(item['obj'].position[1])
      if math.hypot(ox - pos[0], oy - pos[1]) < 3.05:
        self.violations['collision'] = True
    if lat_err > 5.2:
      self.violations['off_road'] = True

    if self.stop_line_s is not None:
      if self.spec.stop_required and (self.stop_line_s - 12.0) <= ego_s <= (self.stop_line_s + 1.5) and speed <= 0.6:
        self.stopped_at_sign = True
      if not self.crossed_stop_line and ego_s_before <= self.stop_line_s + 0.5 and ego_s > self.stop_line_s + 0.5:
        self.crossed_stop_line = True
        if self._cur_light == 'red':
          self.violations['red_light_run'] = True
        if self.spec.stop_required and not self.stopped_at_sign:
          self.violations['stop_sign_miss'] = True

    if ego_s >= self.goal_s:
      self.arrived = True

    done = self.arrived or self.violations['collision'] or self.violations['off_road'] or self.step_idx >= self.spec.max_steps
    return self._make_obs(), done

  def close(self) -> None:
    if self.beacon is not None:
      self.beacon['root'].removeNode()
      self.beacon = None
    if self.env is not None:
      self.env.close()
      self.env = None
