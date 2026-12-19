"""Procedural test split. Privileged world state is confined to scene setup, supervision and scoring."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from metadrive.component.traffic_participants.pedestrian import Pedestrian
from metadrive.component.vehicle.vehicle_type import DefaultVehicle

from .scenarios import DT, ScenarioSpec, UrbanWorldWrapper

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
WEATHER = ('clear', 'clear', 'haze', 'rain')


@dataclass(frozen=True)
class ChallengeSpec(ScenarioSpec):
  exposure: float = 1.0
  weather: str = 'clear'
  severity: float = 0.0
  cross_speed: float = 6.8
  cross_delay: float = 0.2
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


def sample_suite(split, seed, per_family):
  """Randomized instances within known families. Disjoint world seeds, no scenario rejection sampling."""
  if split not in SEED_RANGES or not 1 <= per_family <= 500:
    raise ValueError('bad suite size or split')
  rng = np.random.default_rng(seed)
  lo, hi = SEED_RANGES[split]
  ids = iter(rng.choice(hi - lo, size=len(FAMILIES) * per_family, replace=False) + lo)
  result = []
  for j in range(per_family):
    for i, family in enumerate(FAMILIES):
      world_seed = int(next(ids))
      draw = np.random.default_rng(world_seed)

      def u(lo, hi):
        return round(float(draw.uniform(lo, hi)), 3)

      curved = i in (0, 6)
      intersection = i in (1, 2, 3)
      road = str(draw.choice(['SCSCS', 'SCSC', 'SCCS'])) if curved else ('SXS' if intersection else 'SSS')
      density = u(0.055, 0.16) if i == 0 else (u(0.01, 0.065) if intersection else 0.0)
      speed = u(11.3, 15.0) if curved else u(9.5, 12.5)
      cross = int(draw.integers(1, 3)) if i == 2 else (int(draw.integers(0, 3)) if i == 1 else 0)
      weather = WEATHER[(i + j) % 4]
      turn = ('left' if j % 2 == 0 else 'right') if i == 3 else 'straight'
      lead_s = u(34, 57) if i == 4 else None
      # Walkers cross from the left or right, occasionally pausing on the approach.
      walk_s = u(41.0, 68.0) if i == 5 else None
      pace = u(1.12, 2.15)
      pause = u(0.35, 1.5) if j % 3 == 2 else 0.0
      # Arrival time varies independently of the actual ego policy.
      enter = max(0.05, (walk_s - 5.0) / speed + speed / 5.2 - 6.0 / pace + u(-1.4, 1.7) - pause) if i == 5 else 0.0
      result.append(
        ChallengeSpec(
          scenario_id=f'{split}-{i}-{j:03d}',
          family=family,
          seed=world_seed,
          map_str=road,
          traffic_density=density,
          target_speed_mps=speed,
          max_steps=(680 if i in (2, 4, 5, 6) else 600),
          turn_cmd=turn,
          red_duration_s=u(4.4, 10.0) if i == 1 else 0.0,
          start_green_then_red=(i == 1 and j % 2 == 1),
          stop_required=(i == 2),
          cross_traffic=cross,
          stopped_lead_dist_m=lead_s if j % 2 == 0 else None,
          cutin_dist_m=lead_s if j % 2 else None,
          exposure=u(0.48, 0.85) if (i + j // 2) % 2 else u(0.92, 1.24),
          weather=weather,
          severity=u(0.38, 0.93) if weather != 'clear' else 0.0,
          cross_speed=u(4.2, 8.7),
          cross_delay=u(0.25, 3.25),
          lead_speed=u(7.5, 11.5) if j % 2 == 0 and i == 4 else u(5.4, 9.4),
          merge_speed=u(1.05, 2.45),
          depart_s=u(8.4, 13.0),
          walker_s=walk_s,
          walker_side=1 if j % 2 else -1,
          walker_speed=pace,
          walker_start=round(enter, 3),
          walker_pause=pause,
          curve_lead_s=u(29.0, 46.0) if i == 6 else None,
          curve_brake_s=u(4.0, 8.5),
          curve_low_speed=u(0.8, 4.5),
        )
      )
  return result


def pedestrian_clearance(ego_pos, heading, length, width, xy, radius):
  """Signed distance between pedestrian disc and oriented vehicle rectangle."""
  c, s = math.cos(heading), math.sin(heading)
  dx, dy = xy[0] - ego_pos[0], xy[1] - ego_pos[1]
  x = abs(c * dx + s * dy) - length / 2
  y = abs(-s * dx + c * dy) - width / 2
  return math.hypot(max(0, x), max(0, y)) + min(0, max(x, y)) - radius


class ChallengeWorld(UrbanWorldWrapper):
  """Smooth scripted motion, crossing pedestrians and independent rule checks for new suites."""

  def _at(self, arc, lateral=0.0):
    pt, t = self.geometry.sample(arc)
    return tuple(pt + lateral * np.array([-t[1], t[0]])), math.atan2(t[1], t[0])

  def _setup_lights_and_npcs(self):
    super()._setup_lights_and_npcs()
    sp = self.spec
    self.min_pedestrian_m = None
    self.hold = self.longest_hold = 0
    self.saw_red = False
    self.crossed_bumper = False
    self.crossed_on_red = False
    self.missed_hold = False
    if sp.family in FAMILIES[1:4] and self.stop_line_s is None:
      raise ValueError('requested junction absent')
    if sp.walker_s is not None:
      xy, h = self._at(sp.walker_s, sp.walker_side * 6)
      obj = self.env.engine.spawn_object(Pedestrian, position=xy, heading_theta=h - sp.walker_side * math.pi / 2)
      obj.set_static(True)
      self.custom_npcs.append(dict(obj=obj, kind='pedestrian'))
    if sp.curve_lead_s is not None:
      xy, h = self._at(sp.curve_lead_s)
      obj = self.env.engine.spawn_object(
        DefaultVehicle, vehicle_config={'show_navi_mark': False, 'show_dest_mark': False}, position=xy, heading=h
      )
      obj.set_static(True)
      self.custom_npcs.append(dict(obj=obj, kind='curve', cur_s=sp.curve_lead_s, speed=sp.lead_speed))
    for item in self.custom_npcs:
      if item['kind'] in ('stopped', 'cutin'):
        xy, theta = self._at(item['cur_s'], item.get('cur_lat', 0.0))
        item['obj'].set_position(xy)
        item['obj'].set_heading_theta(theta)
        item['speed'] = 0.0 if item['kind'] == 'stopped' else sp.lead_speed

  def _collect_actors(self):
    data = super()._collect_actors()
    if self.spec.walker_s is not None:
      # Spawned last. Only the privileged reference branch uses these positions.
      data[-1].update(tag='person', label='person')
    return data

  def _step_npcs(self, ego_s, ego_speed):
    sp = self.spec
    t = self.step_idx * DT
    for item in self.custom_npcs:
      npc = item['obj']
      kind = item['kind']
      if kind == 'pedestrian':
        walk = max(0, t - sp.walker_start)
        walk -= np.clip(walk - 2.0 / sp.walker_speed, 0, sp.walker_pause)
        xy, _ = self._at(sp.walker_s, sp.walker_side * (6 - min(walk * sp.walker_speed, 16.0)))
        npc.set_position(xy)
        continue
      if kind == 'cross':
        if t >= sp.cross_delay:
          for dim in ('x', 'y'):
            item[dim] += item['v' + dim] * DT * sp.cross_speed / 6.8
          npc.set_position((item['x'], item['y']))
        continue
      if kind == 'stopped':
        if item['cur_s'] - ego_s <= 18.0 and ego_speed <= 1.2:
          item['hold_ticks'] += 1
        if item['hold_ticks'] >= 25 or t >= sp.depart_s:
          item['speed'] = min(sp.lead_speed, item['speed'] + 2.45 * DT)
      elif kind == 'cutin':
        if ego_s >= item['trigger_s']:
          item['cur_lat'] = max(0, item['cur_lat'] - sp.merge_speed * DT)
      elif kind == 'curve':
        target = sp.curve_low_speed if sp.curve_brake_s <= t <= sp.curve_brake_s + 3.0 else sp.lead_speed + 1.0
        item['speed'] += float(np.clip(target - item['speed'], -2.9 * DT, 2.1 * DT))
      item['cur_s'] += item['speed'] * DT
      xy, h = self._at(item['cur_s'], item.get('cur_lat', 0))
      npc.set_position(xy)
      npc.set_heading_theta(h)

  def step(self, steer_norm, throttle_brake):
    obs, done = super().step(steer_norm, throttle_brake)
    ego = self.env.agent
    if self.spec.walker_s is not None:
      walker = self.custom_npcs[-1]['obj']
      clearance = pedestrian_clearance(obs['pos'], obs['heading'], ego.LENGTH, ego.WIDTH, walker.position, walker.RADIUS)
      self.min_pedestrian_m = min(self.min_pedestrian_m if self.min_pedestrian_m is not None else math.inf, clearance)
      if clearance <= 0 or getattr(ego, 'crash_human', False):
        self.violations['collision'] = True
        done = True
    if self.stop_line_s is not None and not self.crossed_bumper:
      gap = self.stop_line_s - self.geometry.project(obs['pos'], near=obs['ego_s']).s - ego.LENGTH / 2
      self.saw_red |= self._cur_light == 'red'
      self.hold = self.hold + 1 if -0.1 <= gap <= 9.5 and obs['speed'] <= 0.6 else 0
      self.longest_hold = max(self.longest_hold, self.hold)
      if gap < -0.1:
        self.crossed_bumper = True
        self.crossed_on_red = self._cur_light == 'red'
        self.missed_hold = self.spec.stop_required and self.longest_hold < 10
    return obs, done
