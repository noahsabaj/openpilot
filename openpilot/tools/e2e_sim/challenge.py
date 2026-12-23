"""Procedural closed-loop scenarios, the world they run in and the rules it applies.

Privileged world state is confined to scene setup, supervision and scoring. Everything that happens in a world
follows from its spec: signals and cross traffic are timed from an estimate of when a car would get there, never
from what the driver does. A stopped lead is the one exception, it drives on once someone waits behind it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from metadrive.component.traffic_light.base_traffic_light import BaseTrafficLight
from metadrive.component.traffic_participants.pedestrian import Pedestrian
from metadrive.component.vehicle.vehicle_type import DefaultVehicle
from metadrive.envs.metadrive_env import MetaDriveEnv

from .camera_rig import SimBEVBridge, extract_upper_fov_rgb
from .route import Route
from .scenarios import DESIRE_NONE, DESIRE_TURN_LEFT, DESIRE_TURN_RIGHT, DT, SignalBeacon, plan_path

FAMILIES = (
  'highway_curve',
  'signal_intersection',
  'stop_yield_cross',
  'urban_route_turns',
  'cutin_stopped_lead',
  'pedestrian_crossing',
  'bending_lead',
)
SEED_RANGES = {'train': (3000, 10000), 'dev': (10000, 20000), 'test': (20000, 900000)}
LOOKS = tuple((weather, dim) for weather in ('clear', 'clear', 'haze', 'rain') for dim in (False, True))
# Worlds of a family cycle through this many variants, such as left and right turns or the kinds of light.
VARIANTS = {'signal_intersection': 5, 'urban_route_turns': 2, 'cutin_stopped_lead': 2, 'pedestrian_crossing': 6}
# Four signals in five require a stop. The fifth turns green in time and catches a driver who stops for no reason.
LIGHTS = ('red', 'turns_red', 'red', 'turns_red', 'turns_green')

# Unobstructed launch in this simulator: 5 m initial offset, about 2.8 m/s^2 up to the target speed.
START_M, LAUNCH = 5.0, 2.8
YELLOW_S = 3.0
LANE_M = 3.5
WALKER_START_M, WALKER_FIRST_LEG_M, WALKER_PATH_M = 6.0, 2.0, 16.0
SHOULDER_M = 18  # MetaDrive's drivable_area_extension. The stock 7 m ends in a bank that buries people waiting on the right.
OFF_ROAD_M = 5.2
CONTACT_M = 0.45  # MetaDrive sees contacts between ticks, so at the end of one the outlines can be this far apart

# The stop rule: this many ticks in a row at or below this speed, with the bumper this close to the line.
HOLD_TICKS, STOPPED_MPS, STOP_ZONE_M = 10, 0.6, 9.5


@dataclass(frozen=True)
class ChallengeSpec:
  scenario_id: str
  family: str
  seed: int
  map_str: str
  traffic_density: float
  target_speed_mps: float
  max_steps: int = 600  # 30 s at 20 Hz
  turn_cmd: str = 'straight'  # straight | left | right
  light: str = 'none'  # none | red | turns_red | turns_green
  light_lead_s: float = 0.0  # the light starts to change this long before the estimated arrival
  light_tail_s: float = 0.0  # and is red until this long after it
  stop_required: bool = False
  cross_traffic: int = 0
  cross_speed: float = 6.8
  cross_offset_s: float = 0.0  # when the first vehicle passes, from the estimated arrival (signal) or departure (stop sign)
  cross_gap_s: float = 0.0  # when the second follows, from the other side
  cross_side: int = 1  # where the first comes from, 1 is left
  stopped_lead_dist_m: float | None = None
  cutin_dist_m: float | None = None
  exposure: float = 1.0
  weather: str = 'clear'
  severity: float = 0.0
  lead_speed: float = 10.5
  merge_speed: float = 1.5
  depart_s: float = 10.0
  walker_s: float | None = None
  walker_side: int = 1
  walker_speed: float = 1.3
  walker_start: float = 0.0
  walker_pause: float = 0.0
  curve_lead_s: float | None = None
  curve_brake_s: float = 5.0
  curve_low_speed: float = 3.0


def drive_time(distance, speed):
  """Seconds an unobstructed car needs from a standstill: a steady launch, then cruising at `speed`."""
  ramp = speed**2 / (2 * LAUNCH)
  if distance <= ramp:
    return (2 * max(0.0, distance) / LAUNCH) ** 0.5
  return speed / LAUNCH + (distance - ramp) / speed


def stop_and_go_time(to_line, beyond, speed):
  """Seconds until a driver who stops for the line and then goes without looking is `beyond` meters past it."""
  braking = speed / (2 * 2.5)  # extra time from slowing at 2.5 m/s^2 instead of cruising to the same place
  short = 1.1  # where the bumper comes to rest
  return drive_time(to_line - short, speed) + braking + HOLD_TICKS * DT + drive_time(short + beyond, speed)


def sample_suite(split, seed, per_family):
  """Randomized instances within known families. Disjoint world seeds, no scenario rejection sampling."""
  if split not in SEED_RANGES or not 1 <= per_family <= 500:
    raise ValueError('bad suite size or split')
  rng = np.random.default_rng(seed)
  lo, hi = SEED_RANGES[split]
  seeds = rng.choice(hi - lo, size=(per_family, len(FAMILIES)), replace=False) + lo
  looks = [balanced_looks(rng, [j % VARIANTS.get(family, 1) for j in range(per_family)]) for family in FAMILIES]
  return [_instance(split, i, j, int(seeds[j, i]), looks[i][j]) for j in range(per_family) for i in range(len(FAMILIES))]


def balanced_looks(rng, variants):
  """Weather and light level for each world, so that every variant meets all of them equally often and in random order."""
  looks = [None] * len(variants)
  for variant in sorted(set(variants)):
    where = [k for k, v in enumerate(variants) if v == variant]
    pool = [LOOKS[k] for _ in range(len(where) // len(LOOKS) + 1) for k in rng.permutation(len(LOOKS))]
    for k, look in zip(where, pool, strict=False):
      looks[k] = look
  return looks


def appearance(look, draw):
  """The image conditions of one world. They change the pictures only."""
  weather, dim = look
  exposure = draw.uniform(0.48, 0.85) if dim else draw.uniform(0.92, 1.24)
  return {'weather': weather, 'exposure': round(float(exposure), 3), 'severity': round(float(draw.uniform(0.38, 0.93)), 3) if weather != 'clear' else 0.0}


def _instance(split, i, j, world_seed, look):
  """Number `j` of family `i`. The world seed decides everything random about it except `look`."""
  family = FAMILIES[i]
  draw = np.random.default_rng(world_seed)

  def u(lo, hi):
    return round(float(draw.uniform(lo, hi)), 3)

  def side():
    return int(draw.choice([-1, 1]))

  curved = family in ('highway_curve', 'bending_lead')
  speed = u(11.3, 15.0) if curved else u(9.5, 12.5)
  values = {
    'map_str': str(draw.choice(['SCSCS', 'SCSC', 'SCCS'])) if curved else 'SSS',
    'traffic_density': 0.0,
    'max_steps': 760,
    **appearance(look, draw),
  }
  if family == 'highway_curve':
    values.update(traffic_density=u(0.055, 0.16), max_steps=600)
  elif family == 'signal_intersection':
    light = LIGHTS[j % len(LIGHTS)]
    lead = {'red': 0.0, 'turns_red': u(4.2, 6.0), 'turns_green': u(1.5, 4.0)}[light]
    tail = {'red': u(2.0, 6.0), 'turns_red': u(3.5, 6.5), 'turns_green': 0.0}[light]
    cross_speed = u(4.2, 8.7)
    # Cross traffic starts well into the red, so a car that entered on yellow is clear, and is out of the way before green.
    clear = (DefaultVehicle.DEFAULT_LENGTH / 2 + 1.5) / cross_speed
    first = YELLOW_S - lead + 3.4 if light == 'turns_red' else -lead - 5.0
    last = (-lead if light == 'turns_green' else tail) - clear
    passes = sorted((u(first, last), u(first, last)))
    values.update(
      map_str='SXS',
      light=light,
      light_lead_s=lead,
      light_tail_s=tail,
      cross_traffic=int(draw.integers(0, 3)),
      cross_speed=cross_speed,
      cross_offset_s=passes[0],
      cross_gap_s=round(passes[1] - passes[0], 3),
      cross_side=side(),
    )
  elif family == 'stop_yield_cross':
    # The second vehicle keeps the junction busy a little longer. After that every case is clear to go.
    values.update(
      map_str='SXS',
      stop_required=True,
      cross_traffic=int(draw.integers(1, 3)),
      cross_speed=u(4.2, 8.7),
      cross_offset_s=u(-0.7, 0.7),
      cross_gap_s=u(1.0, 2.5),
      cross_side=side(),
    )
  elif family == 'urban_route_turns':
    values.update(map_str='SXS', traffic_density=u(0.01, 0.065), max_steps=600, turn_cmd='left' if j % 2 == 0 else 'right')
  elif family == 'cutin_stopped_lead':
    ahead = u(34.0, 57.0)
    if j % 2 == 0:
      values.update(stopped_lead_dist_m=ahead, lead_speed=u(7.5, 11.5), depart_s=u(8.4, 13.0))
    else:
      values.update(cutin_dist_m=ahead, lead_speed=round(speed * u(0.55, 0.7), 3), merge_speed=u(1.05, 2.45))
  elif family == 'pedestrian_crossing':
    # Walkers cross from the left or right, occasionally pausing on the approach.
    where, pace = u(41.0, 68.0), u(1.12, 2.15)
    pause = u(0.35, 1.5) if j % 3 == 2 else 0.0
    # Without braking, the car and the walker reach the middle of the lane at about the same time.
    meet = drive_time(where - START_M, speed) + u(-1.1, 1.1)
    values.update(
      walker_s=where,
      walker_side=1 if j % 2 else -1,
      walker_speed=pace,
      walker_pause=pause,
      walker_start=round(max(0.05, meet - pause - WALKER_START_M / pace), 3),
    )
  else:
    values.update(curve_lead_s=u(29.0, 46.0), curve_brake_s=u(4.0, 8.5), curve_low_speed=u(0.8, 4.5), lead_speed=u(5.4, 9.4))
  return ChallengeSpec(f'{split}-{i}-{j:03d}', family, world_seed, target_speed_mps=speed, **values)


def pedestrian_clearance(ego_pos, heading, length, width, xy, radius):
  """Signed distance between pedestrian disc and oriented vehicle rectangle."""
  c, s = math.cos(heading), math.sin(heading)
  dx, dy = xy[0] - ego_pos[0], xy[1] - ego_pos[1]
  x = abs(c * dx + s * dy) - length / 2
  y = abs(-s * dx + c * dy) - width / 2
  return math.hypot(max(0, x), max(0, y)) + min(0, max(x, y)) - radius


def rectangles_overlap(a, b):
  """Whether two rectangles touch, each given as (x, y, heading, length, width)."""
  gap = np.array([b[0] - a[0], b[1] - a[1]])
  sides = []
  for _, _, heading, length, width in (a, b):
    ahead = np.array([math.cos(heading), math.sin(heading)])
    sides += [(ahead, length / 2), (np.array([-ahead[1], ahead[0]]), width / 2)]
  return all(abs(gap @ axis) <= sum(half * abs(side @ axis) for side, half in sides) for axis, _ in sides)


def footprint(vehicle):
  return (*vehicle.position, vehicle.heading_theta, vehicle.LENGTH, vehicle.WIDTH)


class ChallengeWorld:
  """A MetaDriveEnv at 20 Hz with a signal, scripted road users, route desires and rule checks.

  Without a rig nothing is rendered. A rig without perception leaves the tracks to the simulator's own actor table.
  """

  def __init__(self, spec: ChallengeSpec, rig=None):
    self.spec, self.rig = spec, rig
    self.env: MetaDriveEnv | None = None
    self.beacon: SignalBeacon | None = None
    self.bev = SimBEVBridge(seed=spec.seed)

  def reset(self) -> dict[str, Any]:
    self.close()
    sp = self.spec
    cfg = {
      'use_render': False,
      'image_observation': self.rig is not None,
      'vehicle_config': {'show_navi_mark': False, 'show_dest_mark': False},
      'map': sp.map_str,
      'traffic_density': sp.traffic_density,
      'num_scenarios': 1,
      'start_seed': sp.seed,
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
    if sp.family == 'pedestrian_crossing' or sp.walker_s is not None:
      cfg['drivable_area_extension'] = SHOULDER_M
    if self.rig is not None:
      self.rig.configure(cfg)
    self.env = MetaDriveEnv(cfg)
    self.env.reset()
    self.bev.reset(seed=sp.seed)

    path = plan_path(self.env, sp.turn_cmd)
    self.route = path.points
    self.geometry = Route(path.points)
    self.route_s = self.geometry.cum
    self.stop_line_s = None if path.line_xy is None else self.geometry.project(path.line_xy).s
    self.junction_m = path.connector_m
    # Capped so every family finishes inside its time budget.
    self.goal_s = min(self.geometry.total - 10.0, 185.0 if self.stop_line_s is None else self.stop_line_s + 70.0)

    self.step_idx = 0
    self.prev_s = START_M
    self.violations = {'collision': False, 'red_light_run': False, 'stop_sign_miss': False, 'off_road': False}
    self.arrived = False
    self.min_pedestrian_m: float | None = None
    self.hold = self.longest_hold = 0
    self.moved = False
    self.stopped_at: float | None = None
    self.crossed_at: float | None = None
    self.light_at_line: str | None = None
    self.post_encroachment_s: float | None = None
    self.arrival_s: float | None = None
    self.custom_npcs: list[dict[str, Any]] = []
    self.traffic_light = None
    self._cur_light = 'none'

    self._setup_lights_and_npcs()
    self._show_light(0.0)
    if self.rig is not None:
      self.rig.mount(self.env.engine, self.env.agent)
    self._locate()
    return self._make_obs()

  def _at(self, arc, lateral=0.0):
    pt, t = self.geometry.sample(arc)
    return tuple(pt + lateral * np.array([-t[1], t[0]])), math.atan2(t[1], t[0])

  # Signals

  def light_at(self, t: float) -> str:
    """The schedule is fixed at reset. It does not wait for a driver or change because of one."""
    sp = self.spec
    if sp.light == 'none':
      return 'none'
    change = self.arrival_s - sp.light_lead_s
    if sp.light == 'turns_green':
      return 'red' if t < change else 'green'
    if sp.light == 'turns_red' and t < change + YELLOW_S:
      return 'green' if t < change else 'yellow'
    return 'red' if t < self.arrival_s + sp.light_tail_s else 'green'

  def _show_light(self, t: float) -> None:
    state = self.light_at(t)
    if state != self._cur_light:
      self._cur_light = state
      getattr(self.traffic_light, 'set_' + state)()
      self.beacon.show(state)

  # Road users

  def _setup_lights_and_npcs(self) -> None:
    sp, ego = self.spec, self.env.agent
    if self.stop_line_s is not None:
      self.arrival_s = drive_time(self.stop_line_s - ego.LENGTH / 2 - START_M, sp.target_speed_mps)
    elif sp.light != 'none' or sp.stop_required or sp.cross_traffic:
      raise ValueError('requested junction absent')
    if sp.light != 'none':
      xy, heading = self._at(self.stop_line_s + 6.0)  # a car waiting at the line still has it in view, except from openpilot's camera
      self.traffic_light = self.env.engine.spawn_object(BaseTrafficLight, lane=ego.navigation.current_lane, position=list(xy))
      self.beacon = SignalBeacon(self.env.engine, xy, heading)
    if sp.cross_traffic:
      self._add_cross_traffic()
    if sp.stopped_lead_dist_m is not None:
      self._add_vehicle('stopped', sp.stopped_lead_dist_m, speed=0.0, hold_ticks=0)
    if sp.cutin_dist_m is not None:
      self._add_vehicle('cutin', sp.cutin_dist_m, speed=sp.lead_speed, cur_lat=3.6, trigger_s=sp.cutin_dist_m - 24.0)
    if sp.curve_lead_s is not None:
      self._add_vehicle('curve', sp.curve_lead_s, speed=sp.lead_speed)
    if sp.walker_s is not None:
      xy, heading = self._at(sp.walker_s, sp.walker_side * WALKER_START_M)
      walker = self.env.engine.spawn_object(Pedestrian, position=xy, heading_theta=heading - sp.walker_side * math.pi / 2)
      walker.set_static(True)
      self._add(obj=walker, kind='pedestrian', spot=sp.walker_s, depth=walker.RADIUS, reach=walker.RADIUS)

  def _add(self, **item) -> None:
    self.custom_npcs.append(item)
    self._place(item, 0.0)

  def _add_vehicle(self, kind, arc, **state) -> None:
    xy, heading = self._at(arc)  # MetaDrive can only create a vehicle on a lane, `_place` moves it from there
    vehicle = self.env.engine.spawn_object(
      DefaultVehicle, vehicle_config={'show_navi_mark': False, 'show_dest_mark': False}, position=xy, heading=heading
    )
    vehicle.set_static(True)
    self._add(obj=vehicle, kind=kind, cur_s=arc, **state)

  def _add_cross_traffic(self) -> None:
    """Right-hand traffic: from the left on the near half of the cross road, from the right on the far half."""
    sp, ego = self.spec, self.env.agent
    if sp.turn_cmd != 'straight':
      raise ValueError('cross traffic is only timed for a car going straight')
    side, passes = sp.cross_side, None
    for _ in range(sp.cross_traffic):
      beyond = self.junction_m / 2 - side * LANE_M / 2
      if passes is not None:
        passes += sp.cross_gap_s
      elif sp.stop_required:
        passes = stop_and_go_time(self.stop_line_s - ego.LENGTH / 2 - START_M, beyond + ego.LENGTH / 2, sp.target_speed_mps) + sp.cross_offset_s
      else:
        passes = self.arrival_s + sp.cross_offset_s
      arc = self.stop_line_s + beyond
      self._add_vehicle('cross', arc, side=side, passes_at=passes, spot=arc, depth=DefaultVehicle.DEFAULT_WIDTH / 2, reach=DefaultVehicle.DEFAULT_LENGTH / 2)
      side = -side

  def _place(self, item, t) -> None:
    sp = self.spec
    if item['kind'] == 'pedestrian':
      walked = max(0.0, t - sp.walker_start)
      walked -= np.clip(walked - WALKER_FIRST_LEG_M / sp.walker_speed, 0.0, sp.walker_pause)
      lateral = WALKER_START_M - min(walked * sp.walker_speed, WALKER_PATH_M)
      item['obj'].set_position(self._at(sp.walker_s, sp.walker_side * lateral)[0])
    elif item['kind'] == 'cross':
      xy, heading = self._at(item['cur_s'], item['side'] * sp.cross_speed * (item['passes_at'] - t))
      item['obj'].set_position(xy)
      item['obj'].set_heading_theta(heading - item['side'] * math.pi / 2)
    else:
      xy, heading = self._at(item['cur_s'], item.get('cur_lat', 0.0))
      item['obj'].set_position(xy)
      item['obj'].set_heading_theta(heading)

  def _step_npcs(self, ego_s, ego_speed) -> None:
    sp, t = self.spec, self.step_idx * DT
    for item in self.custom_npcs:
      if item['kind'] == 'stopped':
        if item['cur_s'] - ego_s <= 18.0 and ego_speed <= 1.2:
          item['hold_ticks'] += 1
        if item['hold_ticks'] >= 25 or t >= sp.depart_s:
          item['speed'] = min(sp.lead_speed, item['speed'] + 2.45 * DT)
      elif item['kind'] == 'cutin' and ego_s >= item['trigger_s']:
        item['cur_lat'] = max(0.0, item['cur_lat'] - sp.merge_speed * DT)
      elif item['kind'] == 'curve':
        target = sp.curve_low_speed if sp.curve_brake_s <= t <= sp.curve_brake_s + 3.0 else sp.lead_speed + 1.0
        item['speed'] += float(np.clip(target - item['speed'], -2.9 * DT, 2.1 * DT))
      if 'speed' in item:
        item['cur_s'] += item['speed'] * DT
      self._place(item, t)

  def _collect_actors(self) -> list[dict[str, Any]]:
    """The simulator's own table of everyone around. Only the privileged reference branch uses it."""
    ego = self.env.agent
    people = [item['obj'] for item in self.custom_npcs if item['kind'] == 'pedestrian']
    vehicles = [v for v in self.env.engine.traffic_manager.vehicles if v.id != ego.id]
    tagged = [(v, 'vehicle') for v in vehicles] + [(p, 'person') for p in people]
    return [{'x': float(o.position[0]), 'y': float(o.position[1]), 'tag': tag} for o, tag in tagged]

  # Rules and measurements

  def _locate(self) -> None:
    self.here = self.geometry.project(self.env.agent.position, near=self.prev_s)
    self.prev_s = self.here.s

  def _check_contact(self) -> None:
    ego = self.env.agent
    x, y, heading, length, width = footprint(ego)
    hit = ego.crash_vehicle or ego.crash_object or ego.crash_human
    close = []
    for item in self.custom_npcs:
      if item['kind'] == 'pedestrian':
        gap = float(pedestrian_clearance((x, y), heading, length, width, item['obj'].position, item['obj'].RADIUS))
        self.min_pedestrian_m = gap if self.min_pedestrian_m is None else min(self.min_pedestrian_m, gap)
        hit |= gap <= 0
        close.append(gap <= CONTACT_M)
      else:
        other = footprint(item['obj'])
        hit |= rectangles_overlap((x, y, heading, length, width), other)
        close.append('spot' in item and rectangles_overlap((x, y, heading, length + 2 * CONTACT_M, width + 2 * CONTACT_M), other))
    self.violations['collision'] |= bool(hit)
    if hit and any(close):
      self.post_encroachment_s = 0.0

  def _check_line(self, shown: str) -> None:
    """Judge the front bumper against the line. `shown` is the light during the tick that just passed."""
    ego = self.env.agent
    if ego.speed > STOPPED_MPS:
      self.moved = True
    elif self.moved and self.stopped_at is None:
      self.stopped_at = self.step_idx * DT
    if self.stop_line_s is None or self.crossed_at is not None:
      return
    bumper = np.array(ego.position) + ego.LENGTH / 2 * np.array([math.cos(ego.heading_theta), math.sin(ego.heading_theta)])
    gap = self.stop_line_s - self.geometry.project(bumper, near=self.prev_s).s
    if gap >= 0:
      self.hold = self.hold + 1 if gap <= STOP_ZONE_M and ego.speed <= STOPPED_MPS else 0
      self.longest_hold = max(self.longest_hold, self.hold)
    else:
      self.crossed_at = self.step_idx * DT
      self.light_at_line = shown
      self.violations['red_light_run'] = shown == 'red'
      self.violations['stop_sign_miss'] = self.spec.stop_required and self.longest_hold < HOLD_TICKS

  def _check_encroachment(self) -> None:
    """How long after one of the two left a shared spot the other one entered it."""
    ego = self.env.agent
    for item in self.custom_npcs:
      if 'spot' not in item:
        continue
      offset = self.geometry.project(item['obj'].position, near=item['spot'], span=10.0).offset
      inside = {
        'ego': abs(self.prev_s - item['spot']) <= item['depth'] + ego.LENGTH / 2,
        'other': abs(offset - self.here.offset) <= item['reach'] + ego.WIDTH / 2,
      }
      if inside['ego']:
        item.setdefault('reached_at', self.step_idx * DT)
      seen = item.setdefault('seen', {})
      seen.update({who: self.step_idx for who, present in inside.items() if present})
      if any(inside.values()) and len(seen) == 2:
        gap = round(abs(seen['ego'] - seen['other']) * DT, 2)
        self.post_encroachment_s = gap if self.post_encroachment_s is None else min(self.post_encroachment_s, gap)

  def checks(self) -> dict[str, Any]:
    """What a pass or a failure in this world says about the driver."""
    now = self.step_idx * DT
    cross = [item for item in self.custom_npcs if item['kind'] == 'cross']
    return {
      'stop_needed': self.spec.light != 'none' and self.light_at(self.arrival_s) in ('red', 'yellow'),
      'light_at_line': self.light_at_line,
      'yielded_to': 0 if self.stopped_at is None else sum(self.stopped_at < item['passes_at'] <= item.get('reached_at', now) for item in cross),
      'post_encroachment_s': self.post_encroachment_s,
      'max_hold_ticks': self.longest_hold,
      'pedestrian_clearance_m': self.min_pedestrian_m,
    }

  # Observations and control

  def _route_features_ego(self, pos, heading) -> tuple[np.ndarray, int]:
    c, s = math.cos(heading), math.sin(heading)
    waypoints = []
    for ahead in (5.0, 15.0, 30.0):
      (x, y), theta = self._at(min(self.geometry.total, self.here.s + ahead))
      dx, dy = x - pos[0], y - pos[1]
      waypoints.append([c * dx + s * dy, -s * dx + c * dy, math.sin(theta - heading), math.cos(theta - heading)])
    desire = DESIRE_NONE
    if self.spec.turn_cmd != 'straight' and -12.0 <= self.stop_line_s - self.here.s <= 28.0:
      desire = DESIRE_TURN_LEFT if self.spec.turn_cmd == 'left' else DESIRE_TURN_RIGHT
    return np.asarray(waypoints, dtype=np.float32), desire

  def _make_obs(self) -> dict[str, Any]:
    ego = self.env.agent
    pos = (float(ego.position[0]), float(ego.position[1]))
    heading, speed = float(ego.heading_theta), float(ego.speed)
    wide = None if self.rig is None else self.rig.capture(self.step_idx)
    ts_ns = int(self.step_idx * DT * 1e9)
    if self.rig is not None and self.rig.perception is not None:
      tracks, _ = self.rig.track(ts_ns, pos, heading, speed)
    else:
      tracks, _ = self.bev.step(ts_ns, pos, heading, speed, self._collect_actors())
    waypoints, desire = self._route_features_ego(pos, heading)
    return {
      't_s': self.step_idx * DT,
      'step': self.step_idx,
      'pos': pos,
      'heading': heading,
      'speed': speed,
      'ego_s': self.here.s,
      'lat_err_m': self.here.error,
      'geometry': self.geometry,
      'route': self.route,
      'route_s': self.route_s,
      'rgb_wide': wide,
      'upper_rgb': None if wide is None else extract_upper_fov_rgb(wide),
      'pair_yuv6': getattr(self.rig, 'pair_yuv6', None),
      'bev_tracks': tracks,
      'route_waypoints_ego': waypoints,
      'desire_id': desire,
      'stop_line_dist_m': None if self.stop_line_s is None else self.stop_line_s - self.here.s,
      'stop_required': self.spec.stop_required,
      'traffic_light_state': self._cur_light,
      'target_speed_mps': self.spec.target_speed_mps,
    }

  def step(self, steer_norm: float, throttle_brake: float) -> tuple[dict[str, Any], bool]:
    self.step_idx += 1
    shown = self._cur_light
    self._show_light(self.step_idx * DT)
    self._step_npcs(self.prev_s, float(self.env.agent.speed))
    self.env.step([float(np.clip(steer_norm, -1.0, 1.0)), float(np.clip(throttle_brake, -1.0, 1.0))])
    self._locate()
    self._check_contact()
    self._check_line(shown)
    self._check_encroachment()
    self.violations['off_road'] |= self.here.error > OFF_ROAD_M
    self.arrived = self.prev_s >= self.goal_s
    done = self.arrived or self.violations['collision'] or self.violations['off_road'] or self.step_idx >= self.spec.max_steps
    return self._make_obs(), done

  def close(self) -> None:
    if self.beacon is not None:
      self.beacon.remove()
      self.beacon = None
    if self.env is not None:
      self.env.close()
      self.env = None
