"""Road geometry, scenario timing, rules and split integrity. Nothing here is rendered."""

from collections import Counter
from dataclasses import replace
import json
import math
import numpy as np
import pytest

from . import validity
from .challenge import (
  FAMILIES,
  SHOULDER_M,
  YELLOW_S,
  ChallengeSpec,
  ChallengeWorld,
  drive_time,
  footprint,
  pedestrian_clearance,
  rectangles_overlap,
  sample_suite,
)
from .policies import make_policy
from .route import Route, RoadTracks, lead_accel, conflict, encode_road
from .sensors import calibration, MOUNTS, stress_rgb
from .scenarios import DESIRE_NONE, DESIRE_TURN_LEFT, DESIRE_TURN_RIGHT, DT
from openpilot.tools.surround_lab.bev import EgoTrack
from openpilot.tools.surround_lab.rig import View


def car(x, y, v=0.0, vy=0.0, key=1):
  return EgoTrack(key, 'vehicle', x, y, v, vy, math.hypot(x, y), 0.0, 0.9, 6, 0, True, (View.FRONT,))


def test_road_bend_and_adjacent_lane():
  t = np.linspace(0, math.pi / 2, 201)
  route = Route(np.c_[30 * np.sin(t), 30 - 30 * np.cos(t)])
  xy, d = route.sample(20.0)
  adjacent = xy + 3.6 * np.array([-d[1], d[0]])
  lead = car(*xy, *(d * 3))
  other = car(*adjacent, *(d * 3), key=2)
  assert lead.y > 2.0
  (a, b), v = route.relative([lead, other], (0.0, 0.0), 0.0, 12.0, near=0.0)
  assert a.x == pytest.approx(20.0, abs=0.02) and abs(a.y) < 0.01 and a.vx == pytest.approx(3.0, abs=0.01)
  assert b.y == pytest.approx(3.6, abs=0.01) and 11.9 < v <= 12.0
  assert lead_accel([a, b], v)[0] < 0 and lead_accel([b], v) == (None, None)
  assert encode_road([b, a], v)[0][0, 5] == 1


def test_orthogonal_projection_endpoints_and_bad_input():
  route = Route([[0, 0], [0, 0], [10, 0], [20, 0]])
  assert route.project([-4.0, 2.0]).s == -4.0
  assert route.project([24.0, -2.0]).s == 24.0
  assert route.project([9.0, 1.5]).offset == 1.5
  for points in ([[1.0, 1.0]], [[2.0, 2.0], [2.0, 2.0]], [[np.nan, 0.0], [3.0, 0.0]]):
    with pytest.raises(ValueError):
      Route(points)
  with pytest.raises(ValueError):
    route.project([0.0, np.nan])


def test_behind_and_pedestrian_crossing():
  assert conflict(car(-1.0, 0.0), 10) == (False, False)
  walker = replace(car(16.0, 4.0, 0.0, -2.0), tag='person')
  assert conflict(walker, 9.0)[1] and lead_accel([walker], 9.0)[0] < 0
  assert not any(conflict(replace(walker, vy=2.0), 9.0))
  assert not any(conflict(replace(walker, confirmed=False), 9.0))


def test_track_history_does_not_bleed_between_ids():
  road = RoadTracks()
  frame = {'pos': (0.0, 0.0), 'heading': 0.0, 'speed': 4.0, 'geometry': Route([[0.0, 0.0], [50.0, 0.0]]), 'bev_tracks': [car(14.0, 0.0, 4.0)]}
  road.step(frame)
  a, _ = road.step(dict(frame, bev_tracks=[car(15.0, 0.0, 12.0)]))
  assert 4.0 < a[0].vx < 12.0
  b, _ = road.step(dict(frame, bev_tracks=[car(15.0, 0.0, 12.0, key=2)]))
  assert b[0].vx == 12.0
  assert not road.step(dict(frame, bev_tracks=[]))[0]


def test_every_bearing_has_camera_coverage():
  angles = np.radians(np.arange(360))
  pts = np.c_[np.cos(angles), np.sin(angles), np.zeros_like(angles)]
  count = np.zeros(len(pts), int)
  for role, (_, _, fov, _, _) in MOUNTS.items():
    vertical = 2 * math.degrees(math.atan(0.5 * math.tan(math.radians(fov) * 0.5)))
    cam = calibration(role, (512, 256), 1.8, (fov, vertical))
    count += cam.project(pts, parallel=True)[-1]
  assert count.min() >= 1 and np.mean(count > 1) > 0.4


def test_disjoint_seeds_and_reproducible_variation():
  suites = [sample_suite(split, 73, 20) for split in ('train', 'dev', 'test')]
  keys = [x.seed for s in suites for x in s]
  assert len(keys) == len(set(keys)) and suites[2] == sample_suite('test', 73, 20)
  assert len(suites[2]) == 140 and len(FAMILIES) == 7
  for fam in FAMILIES:
    group = [x for x in suites[-1] if x.family == fam]
    assert len(group) == 20 and {x.weather for x in group} == {'rain', 'clear', 'haze'}
    assert len({x.exposure for x in group}) >= 16
  assert len({s.map_str for s in suites[-1] if s.family == 'highway_curve'}) > 1
  assert {s.walker_side for s in suites[-1] if s.walker_s} == {1, -1}


def test_every_variant_meets_every_kind_of_weather():
  # In 1.0.0 left turns came with rain and right turns with haze, so a result for one could be about the other.
  suite = sample_suite('test', 12, 48)
  variant = {
    'signal_intersection': lambda s: s.light,
    'urban_route_turns': lambda s: s.turn_cmd,
    'cutin_stopped_lead': lambda s: s.cutin_dist_m is None,
    'pedestrian_crossing': lambda s: (s.walker_side, s.walker_pause > 0),
  }
  for family in FAMILIES:
    groups = {}
    for s in (s for s in suite if s.family == family):
      groups.setdefault(variant.get(family, lambda _: 0)(s), []).append((s.weather, s.exposure < 0.9))
    for looks in groups.values():
      count = Counter(looks)
      assert set(count) == {(w, dim) for w in ('clear', 'haze', 'rain') for dim in (False, True)}
      wet = [count[w, dim] for w in ('haze', 'rain') for dim in (False, True)]
      assert max(wet) - min(wet) <= 2


def test_footprint_rotation_and_image_stress():
  assert pedestrian_clearance((0.0, 0.0), 0.0, 4.0, 2.0, (2.2, 0.2), 0.3) < 0
  assert pedestrian_clearance((0.0, 0.0), math.pi / 2, 4.0, 2.0, (2.2, 0.2), 0.3) > 0
  sp = next(s for s in sample_suite('dev', 99, 4) if s.weather == 'rain')
  a = np.full((64, 128, 3), 100, np.uint8)
  p = stress_rgb(a, sp, 4, View.FRONT)
  np.testing.assert_array_equal(p, stress_rgb(a, sp, 4, View.FRONT))
  assert np.any(p != a) and np.any(p != stress_rgb(a, sp, 8, View.FRONT))


def test_rectangles():
  car_ = (0.0, 0.0, 0.0, 4.0, 2.0)
  assert rectangles_overlap(car_, (3.9, 1.9, 0.0, 4.0, 2.0)) and not rectangles_overlap(car_, (4.1, 0.0, 0.0, 4.0, 2.0))
  assert not rectangles_overlap(car_, (0.0, 2.1, 0.0, 4.0, 2.0)) and rectangles_overlap(car_, (0.0, 2.1, math.pi / 2, 4.0, 2.0))
  # Bounding boxes meet at this corner, the rectangles do not.
  assert not rectangles_overlap(car_, (2.8, 1.8, -math.pi / 4, 4.0, 2.0)) and rectangles_overlap(car_, (2.6, 1.6, -math.pi / 4, 4.0, 2.0))


def test_signals_need_a_stop_four_times_in_five():
  signals = [s for s in sample_suite('dev', 3, 40) if s.family == 'signal_intersection']
  assert [s.light for s in signals[:5]] == ['red', 'turns_red', 'red', 'turns_red', 'turns_green']
  assert sum(s.light == 'turns_green' for s in signals) == 8
  assert all(s.light == 'none' for s in sample_suite('dev', 3, 5) if s.family != 'signal_intersection')


@pytest.fixture
def start():
  """Opens unrendered worlds, one at a time because MetaDrive cannot hold two."""
  worlds = []

  def begin(spec):
    for world in worlds:
      world.close()
    world = ChallengeWorld(spec)
    worlds.append(world)
    return world, world.reset()

  yield begin
  for world in worlds:
    world.close()


@pytest.fixture
def scene(start):
  """A world without traffic, and a function that runs one tick at a set speed, from a set place if given."""

  def begin(family, road='SXS', **settings):
    world, _ = start(ChallengeSpec('rules', family, 210, road, 0.0, 10.0, 900, **settings))

    def tick(arc=None, speed=0.0, lateral=0.0):
      car = world.env.agent
      if arc is not None:
        car.set_position(world._at(arc, lateral)[0])
        world.prev_s = arc
      car.set_velocity([math.cos(car.heading_theta), math.sin(car.heading_theta)], speed)
      return world.step(0.0, 0.0)[1]

    return world, tick

  return begin


def finish(world, obs, name):
  """Drives a named driver to the end. Returns every observation."""
  driver, seen, done = make_policy(name), [obs], False
  driver.reset(world.spec)
  while not done:
    action = driver.step(obs)
    obs, done = world.step(action.steer_norm, action.throttle_brake)
    seen.append(obs)
  return seen


# The stop line


def roll_over_the_line(world, tick):
  for _ in range(100):
    if world.crossed_at is not None:
      break
    tick(speed=4.0)
  assert world.crossed_at is not None


def test_rolling_through_a_stop(scene):
  world, tick = scene('stop_yield_cross', stop_required=True)
  tick(world.stop_line_s - 15, 4.0)
  roll_over_the_line(world, tick)
  assert world.longest_hold == 0 and world.violations['stop_sign_miss']


@pytest.mark.parametrize('ticks', [9, 10])
def test_stop_needs_ten_ticks(scene, ticks):
  world, tick = scene('stop_yield_cross', stop_required=True)
  for _ in range(ticks):
    tick(world.stop_line_s - 6)
  roll_over_the_line(world, tick)
  assert world.longest_hold == ticks and world.violations['stop_sign_miss'] == (ticks < 10)


@pytest.mark.parametrize('bumper_gap,counts', [(10.0, False), (9.0, True), (0.2, True)])
def test_a_stop_counts_close_to_the_line(scene, bumper_gap, counts):
  world, tick = scene('stop_yield_cross', stop_required=True)
  for _ in range(12):
    tick(world.stop_line_s - world.env.agent.LENGTH / 2 - bumper_gap)
  assert (world.longest_hold >= 10) == counts


def test_the_bumper_runs_the_red(scene):
  world, tick = scene('signal_intersection', light='red', light_tail_s=30.0)
  front = world.env.agent.LENGTH / 2
  tick(world.stop_line_s - front - 0.3)
  assert world.crossed_at is None and not world.violations['red_light_run']
  tick(world.stop_line_s - front + 0.3)
  assert world.violations['red_light_run']


def test_crossing_on_yellow_is_legal(scene):
  world, tick = scene('signal_intersection', light='turns_red', light_lead_s=5.0, light_tail_s=5.0)
  tick()
  while world.light_at((world.step_idx + 2) * DT) != 'red':
    tick()
  assert world._cur_light == 'yellow'
  front = world.env.agent.LENGTH / 2
  tick(world.stop_line_s - front + 0.3)
  while world._cur_light != 'red':
    tick()
  # The middle of the car passes the line on red, and later the whole car does.
  for _ in range(40):
    tick(speed=5.0)
  assert world._cur_light == 'red' and world.prev_s > world.stop_line_s + front and not any(world.violations.values())
  assert world.checks()['light_at_line'] == 'yellow'


# Signals and cross traffic


@pytest.mark.parametrize('light', ['red', 'turns_red', 'turns_green'])
def test_the_light_follows_its_schedule_whatever_the_driver_does(scene, light):
  lead, tail = {'red': (0.0, 4.0), 'turns_red': (5.0, 4.0), 'turns_green': (3.0, 0.0)}[light]
  world, tick = scene('signal_intersection', light=light, light_lead_s=lead, light_tail_s=tail)
  arrival = world.arrival_s
  assert arrival == pytest.approx(drive_time(world.stop_line_s - 5.0 - world.env.agent.LENGTH / 2, 10.0))
  expected = {
    'red': [(0.0, 'red'), (arrival + tail, 'green')],
    'turns_red': [(0.0, 'green'), (arrival - lead, 'yellow'), (arrival - lead + YELLOW_S, 'red'), (arrival + tail, 'green')],
    'turns_green': [(0.0, 'red'), (arrival - lead, 'green')],
  }[light]
  for _ in range(int((arrival + tail + 1) / DT)):
    tick()  # never moves
    now = world.step_idx * DT
    assert world._cur_light == [state for since, state in expected if since <= now][-1]
  assert world.checks()['stop_needed'] == (light != 'turns_green')


def test_an_unobstructed_car_arrives_when_estimated(start):
  world, obs = start(ChallengeSpec('rules', 'signal_intersection', 210, 'SXS', 0.0, 11.0))
  arrived = next(o['t_s'] for o in finish(world, obs, 'blind') if o['stop_line_dist_m'] <= world.env.agent.LENGTH / 2)
  assert arrived == pytest.approx(world.arrival_s, abs=0.3)


def test_cross_traffic_is_smooth_in_its_lanes_and_never_overlaps(start):
  specs = [s for s in sample_suite('dev', 31, 20) if s.cross_traffic == 2]
  assert {s.family for s in specs} == {'signal_intersection', 'stop_yield_cross'}
  for spec in specs[:12]:
    world, _ = start(spec)
    items = [i for i in world.custom_npcs if i['kind'] == 'cross']
    middle = world.stop_line_s + world.junction_m / 2
    assert {(i['side'], round(i['cur_s'] - middle, 2)) for i in items} == {(1, -1.75), (-1, 1.75)}
    last = [np.array(i['obj'].position) for i in items]
    for _ in range(int((max(i['passes_at'] for i in items) + 3) / DT)):
      world.step(0.0, -1.0)
      for k, item in enumerate(items):
        now = np.array(item['obj'].position)
        assert np.linalg.norm(now - last[k]) == pytest.approx(spec.cross_speed * DT, abs=1e-3)
        last[k] = now
        offset = world.geometry.project(now, near=middle).offset
        assert offset * item['side'] == pytest.approx(spec.cross_speed * (item['passes_at'] - world.step_idx * DT), abs=0.02)
        if spec.light != 'none' and abs(offset) < item['reach'] + world.env.agent.WIDTH / 2:
          assert world._cur_light == 'red'
      assert not rectangles_overlap(*(footprint(i['obj']) for i in items))


def test_cross_traffic_needs_a_junction_to_cross(start):
  with pytest.raises(ValueError, match='junction absent'):
    start(ChallengeSpec('rules', 'straight', 210, 'SSS', 0.0, 10.0, cross_traffic=1))


# Collisions, progress and measurements


@pytest.mark.parametrize('lateral,hit', [(1.5, True), (1.8, True), (2.0, False), (3.0, False)])
def test_passing_a_parked_vehicle(scene, lateral, hit):
  world, tick = scene('cutin_stopped_lead', 'SSS', stopped_lead_dist_m=45.0)
  tick(45.0, 5.0, lateral)
  assert world.violations['collision'] == hit


def test_leaving_the_road(scene):
  world, tick = scene('straight', 'SSS')
  assert not tick(60.0, 5.0, 3.8) and not world.violations['off_road']
  assert tick(62.0, 5.0, 6.5) and world.violations['off_road']


@pytest.mark.parametrize('road', ['SSS', 'SCSCS'])
def test_finishing_exactly_at_the_goal(scene, road):
  world, tick = scene('straight', road)
  assert not tick(world.goal_s - 0.2) and not world.arrived
  assert tick(world.goal_s + 0.05) and world.arrived and not any(world.violations.values())


def test_progress_is_exact(scene):
  world, tick = scene('straight', 'SCSCS')
  for arc in np.arange(20.0, 150.0, 7.3):
    tick(arc, lateral=0.4)
    assert world.here.s == pytest.approx(arc, abs=0.05) and world.here.error == pytest.approx(0.4, abs=0.05)


@pytest.mark.parametrize('lateral', [0.0, 2.0])
def test_time_between_the_car_and_a_walker_on_one_spot(scene, lateral):
  world, tick = scene('pedestrian_crossing', 'SSS', walker_s=60.0, walker_speed=2.0, walker_start=0.0)
  while world.step_idx < 120:
    tick(30.0, 0.0, lateral)
  assert world.post_encroachment_s is None  # only one of them has been there
  tick(60.0, 0.0, lateral)
  gone = (6.0 - lateral + world.custom_npcs[0]['reach'] + world.env.agent.WIDTH / 2) / 2.0
  assert world.post_encroachment_s == pytest.approx(121 * DT - gone, abs=0.25)
  assert world.checks()['post_encroachment_s'] == world.post_encroachment_s and not world.violations['collision']


@pytest.mark.parametrize('lateral', [0.0, 1.2])
def test_a_collision_leaves_no_time_between_the_two(scene, lateral):
  world, tick = scene('pedestrian_crossing', 'SSS', walker_s=60.0, walker_side=1, walker_speed=1.3, walker_start=0.0)
  while not world.violations['collision'] and world.step_idx < 160:
    tick(60.0, 0.0, lateral)
  assert world.violations['collision'] and world.post_encroachment_s == 0.0


def test_vehicles_that_were_given_way(start):
  spec = next(s for s in sample_suite('dev', 31, 20) if s.stop_required and s.cross_traffic == 2)
  world, obs = start(spec)
  finish(world, obs, 'oracle')
  checks = world.checks()
  assert world.arrived and checks['yielded_to'] == 2 and checks['post_encroachment_s'] > 0 and checks['max_hold_ticks'] >= 10


def test_hitting_a_walker(scene):
  world, tick = scene('pedestrian_crossing', 'SSS', walker_s=60.0, walker_speed=2.0, walker_start=0.0)
  while world.step_idx < 59:
    tick(30.0)
  assert tick(60.0) and world.violations['collision'] and world.checks()['post_encroachment_s'] == 0.0
  assert json.loads(json.dumps([world.violations, world.checks()])) == [world.violations, world.checks()]


def test_every_pedestrian_world_has_a_flat_shoulder(start):
  for spec in sample_suite('dev', 3, 1):
    world, _ = start(spec)
    assert world.env.config['drivable_area_extension'] == (SHOULDER_M if spec.family == 'pedestrian_crossing' else 7)


# Routes


@pytest.mark.parametrize('turn,desire,angle', [('left', DESIRE_TURN_LEFT, 90.0), ('right', DESIRE_TURN_RIGHT, -90.0)])
def test_turn_desire_and_final_heading(start, turn, desire, angle):
  world, first = start(ChallengeSpec('rules', 'urban_route_turns', 215, 'SXS', 0.0, 10.5, turn_cmd=turn))
  seen = finish(world, first, 'oracle')
  assert world.arrived and {o['desire_id'] for o in seen} == {DESIRE_NONE, desire}
  assert abs(math.degrees(seen[-1]['heading'] - first['heading']) - angle) < 15.0


@pytest.mark.parametrize('road', ['STS', 'SSS'])
def test_an_impossible_turn_is_an_error(start, road):
  # The first of these maps has a junction without a branch to the left, the second has no junction.
  with pytest.raises(ValueError, match='left'):
    start(ChallengeSpec('rules', 'urban_route_turns', 219, road, 0.0, 10.5, turn_cmd='left'))


# Validity


@pytest.mark.parametrize('family', ['signal_intersection', 'stop_yield_cross', 'cutin_stopped_lead', 'pedestrian_crossing', 'bending_lead'])
def test_the_suite_catches_a_driver_who_does_not_look(family):
  specs = [s for s in sample_suite('dev', 47, 5) if s.family == family]
  blind = [validity.drive(s, 'blind')['passed'] for s in specs]
  if family == 'signal_intersection':
    assert blind == [s.light == 'turns_green' for s in specs]
  else:
    assert sum(blind) <= 2


def test_the_gate_names_what_is_wrong():
  specs = [s for s in sample_suite('dev', 47, 5) if s.family in ('signal_intersection', 'stop_yield_cross')]
  good = {'blind': [s.light == 'turns_green' for s in specs], 'oracle': [True] * len(specs)}
  table = validity.tabulate(specs, good)
  assert validity.problems(table) == [] and 'signal, turns_green' in validity.render(table)
  assert [row['worlds'] for row in table] == [10, 5, 2, 2, 1, 4, 5]
  sleepy = validity.problems(validity.tabulate(specs, dict(good, blind=[True] * len(specs))))
  assert len(sleepy) == 2 and 'stop needed' in sleepy[0] and 'stop_yield_cross' in sleepy[1]
  assert len(validity.problems(validity.tabulate(specs, dict(good, oracle=[False] * len(specs))))) == 3
  assert 'turns_green' in validity.problems(validity.tabulate(specs, dict(good, blind=[False] * len(specs))))[0]


def test_the_gate_drives_the_worlds_and_raises():
  spec = next(s for s in sample_suite('dev', 47, 1) if s.light == 'red')
  assert validity.check([spec], workers=1)[0] == {'group': 'all', 'worlds': 1, 'blind_failed': 1, 'reference_passed': 1}
  with pytest.raises(ValueError, match='signal, stop needed'):
    validity.check([replace(spec, light_tail_s=-5.0)], workers=1)
