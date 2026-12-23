"""The scripted drivers, and what the stock openpilot model is given to look at."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import math
import multiprocessing
import os
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from panda3d.core import CardMaker
import pytest

from openpilot.common.transformations.model import medmodel_frame_from_calib_frame, sbigmodel_frame_from_calib_frame
from openpilot.tools.e2e_sim import lean
from openpilot.tools.e2e_sim.camera_rig import rgb_to_openpilot_yuv6
from openpilot.tools.e2e_sim.challenge import ChallengeSpec, ChallengeWorld
from openpilot.tools.e2e_sim.openpilot_view import CAMERA_HEIGHT_M, OpenpilotRig
from openpilot.tools.e2e_sim.policies import BlindPolicy, OpenpilotStockPolicy, OracleExpertPolicy, _pure_pursuit_curvature, exact_controls
from openpilot.tools.e2e_sim.route import Route
from openpilot.tools.e2e_sim.scenarios import DESIRE_NONE, DESIRE_TURN_LEFT
from openpilot.tools.e2e_sim.sensors import stress_rgb
from openpilot.tools.surround_lab.bev import EgoTrack
from openpilot.tools.surround_lab.rig import View

STRAIGHT = ChallengeSpec('view', 'straight', 210, 'SSS', 0.0, 8.0)
needs_model = pytest.mark.skipif(not Path(os.environ.get('MODELS', ''), 'driving_supercombo.onnx').is_file(), reason='no openpilot model in $MODELS')
# Meters forward, right and down from the camera, as openpilot counts them. The last three are outside the narrow view.
POINTS = ((30, 0, 0.7), (30, -6, 0.2), (45, 9, 0.5), (60, -3, -1.5), (25, 2.5, 0.2), (22, 10, -1.5), (20, -8, -4.0), (30, 3, -7.0))


def look(**changes):
  straight = np.column_stack([np.arange(0.0, 200.0), np.zeros(200)])
  return {
    'step': 0,
    'pos': (0.0, 0.0),
    'heading': 0.0,
    'speed': 8.0,
    'ego_s': 0.0,
    'geometry': Route(straight),
    'bev_tracks': [],
    'desire_id': DESIRE_NONE,
    'stop_line_dist_m': None,
    'stop_required': False,
    'traffic_light_state': 'none',
    'target_speed_mps': 10.0,
    **changes,
  }


def drive(policy, obs):
  policy.reset(None)
  return policy.step(obs)


@pytest.mark.parametrize('side', [1, -1])
def test_pure_pursuit_finds_the_exact_arc(side):
  angle = np.linspace(0.0, 1.5, 3000)
  circle = Route(20.0 * np.column_stack([np.sin(angle), side * (1.0 - np.cos(angle))]))
  # Progress between any two route points must not change the answer.
  for s in (0.0, 3.3, 7.77):
    (x, y), tangent = circle.sample(s)
    obs = look(geometry=circle, ego_s=s, pos=(x, y), heading=math.atan2(tangent[1], tangent[0]))
    assert _pure_pursuit_curvature(obs, 6.2) == pytest.approx(side / 20.0, rel=2e-3)


def test_blind_driver_only_misses_what_it_cannot_see():
  car = EgoTrack(1, 'vehicle', 15.0, 0.0, 0.0, 0.0, 15.0, 0.0, 0.95, 6, 0, True, (View.FRONT,))
  person = replace(car, tag='person')
  for hazard in ({'traffic_light_state': 'red', 'stop_line_dist_m': 12.0}, {'bev_tracks': [car]}, {'bev_tracks': [person]}):
    assert drive(OracleExpertPolicy(), look(**hazard)).accel_mps2 < -1.0
    assert drive(BlindPolicy(), look(**hazard)) == drive(BlindPolicy(), look())
  sign = look(stop_required=True, stop_line_dist_m=12.0)
  assert drive(BlindPolicy(), sign) == drive(OracleExpertPolicy(), sign)
  assert drive(BlindPolicy(), sign).accel_mps2 < -1.0


def luma(tensor):
  image = np.empty((256, 512))
  for q in range(4):
    image[q % 2 :: 2, q // 2 :: 2] = tensor[q]
  return image


def measure_cards(use_lean):
  """Put small cards at known places in front of the car. Returns the expected and the drawn image positions."""
  if use_lean:
    lean.install()
    lean.preload()
  rig = OpenpilotRig(STRAIGHT)
  world = ChallengeWorld(STRAIGHT, rig)
  try:
    world.reset()
    ego, engine = world.env.agent, world.env.engine
    before = rig.pair_yuv6
    ahead = np.array([math.cos(ego.heading_theta), math.sin(ego.heading_theta)])
    right = np.array([ahead[1], -ahead[0]])
    for x, y, z in POINTS:
      maker = CardMaker('mark')
      maker.setFrame(-0.01 * x, 0.01 * x, -0.01 * x, 0.01 * x)
      card = engine.render.attachNewNode(maker.generate())
      card.setPos(*(np.array(ego.position) + x * ahead + y * right), CAMERA_HEIGHT_M - z)
      card.setH(math.degrees(ego.heading_theta) - 90.0)
      card.setShaderOff(1)
      card.setLightOff(1)
      card.setTwoSided(True)
      card.setColor(1.0, 0.0, 1.0, 1.0, 1)
    for _ in range(2):
      engine.graphicsEngine.renderFrame()
    rig.capture(1)
    found = []
    for name, projection, old, new in zip(
      ('narrow', 'wide'), (medmodel_frame_from_calib_frame, sbigmodel_frame_from_calib_frame), before, rig.pair_yuv6, strict=True
    ):
      changed = np.abs(luma(new) - luma(old)) > 12
      for point in POINTS:
        u, v, w = projection @ [*point, 1.0]
        u, v = u / w, v / w
        if not (12 < u < 500 and 12 < v < 244):
          continue
        rows, columns = np.nonzero(changed[int(v) - 12 : int(v) + 13, int(u) - 12 : int(u) + 13])
        found.append((name, u, v, columns.mean() + int(u) - 12 + 0.5, rows.mean() + int(v) - 12 + 0.5))
    # The yellow line is the left edge of the ego's 3.5 m lane, so its slope in the image gives the camera's height.
    image = rig.rgb[View.FRONT].astype(int)
    slope = []
    for row in range(400, 512, 4):
      yellow = np.flatnonzero((image[row, :, 0] - image[row, :, 2] > 90) & (image[row, :, 0] > 100))
      if len(yellow) > 1:
        slope.append((512.0 - yellow.mean() - 0.5) / (row + 0.5 - 303.6))
    return found, 1.75 / np.median(slope)
  finally:
    world.close()


@pytest.mark.parametrize('use_lean', [False, True])
def test_views_match_openpilots_own_intrinsics(use_lean):
  # In a process of its own, because the lean patches cannot be taken back.
  with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context('spawn')) as pool:
    found, height = pool.submit(measure_cards, use_lean).result()
  assert [name for name, *_ in found].count('narrow') == 5 and [name for name, *_ in found].count('wide') == len(POINTS)
  for name, u, v, x, y in found:
    assert math.hypot(x - u, y - v) < 1.0, (name, u, v, x, y)
  assert height == pytest.approx(CAMERA_HEIGHT_M, abs=0.05)


def test_views_share_the_visibility_stress():
  spec = replace(STRAIGHT, weather='rain', severity=0.8, exposure=0.6)
  image = np.random.default_rng(3).integers(0, 255, (512, 1024, 3), dtype=np.uint8)
  rig = OpenpilotRig(spec)
  rig._sensors = {View.FRONT: SimpleNamespace(get_rgb_array_cpu=lambda: image[..., ::-1])}
  rig.captures, rig.exposures, rig.last_step = {View.FRONT: 0}, 0, -1
  for step in range(2):
    seen = stress_rgb(image, spec, step, View.FRONT)
    np.testing.assert_array_equal(rig.capture(step), seen)
    np.testing.assert_array_equal(rig.pair_yuv6[0], rgb_to_openpilot_yuv6(seen[256:, 256:768]))
    np.testing.assert_array_equal(rig.pair_yuv6[1], rgb_to_openpilot_yuv6(cv2.resize(seen, (512, 256), interpolation=cv2.INTER_AREA)))
  assert rig.captures == {View.FRONT: 2} and rig.exposures == 2


@needs_model
def test_openpilot_gets_nothing_else_and_survives_a_fork():
  policy = OpenpilotStockPolicy()
  pair = np.random.default_rng(1).integers(0, 255, (2, 6, 128, 256), dtype=np.uint8)
  desires = []

  def run():
    policy.reset(None)
    desires.clear()
    for desire in (DESIRE_NONE, DESIRE_TURN_LEFT, DESIRE_TURN_LEFT, DESIRE_NONE, DESIRE_TURN_LEFT):
      action = policy.step({'pair_yuv6': pair, 'speed': 6.0, 'desire_id': desire, 'target_speed_mps': 12.0})
      desires.append(policy.feed['desire'].copy())
    return action

  first = run()
  assert math.isfinite(first.accel_mps2) and math.isfinite(first.steer_norm)
  assert [d[DESIRE_TURN_LEFT] for d in desires] == [0.0, 1.0, 0.0, 0.0, 1.0] and np.sum(desires) == 2.0
  child = os.fork()
  if child == 0:
    os._exit(0 if run() == first else 1)
  assert os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]) == 0


@pytest.mark.parametrize('speed', [4.0, 8.0, 12.0])
def test_the_car_does_what_openpilot_asks(speed):
  world = ChallengeWorld(STRAIGHT)
  try:
    for wanted in (-3.0, -1.0, -0.2, 0.5, 1.5):
      world.reset()
      car = world.env.agent
      car.set_velocity([math.cos(car.heading_theta), math.sin(car.heading_theta)], speed)
      speeds = []
      for _ in range(12):
        world.step(*exact_controls(0.0, wanted))
        speeds.append(car.speed)
      assert (speeds[-1] - speeds[1]) / 0.5 == pytest.approx(wanted, abs=0.15)
    for wanted in (0.02, -0.05):
      world.reset()
      car = world.env.agent
      car.set_velocity([math.cos(car.heading_theta), math.sin(car.heading_theta)], speed)
      turned = []
      for _ in range(16):
        world.step(*exact_controls(wanted, 0.3))
        turned.append((car.heading_theta, car.speed))
      distance = sum(v for _, v in turned[5:]) * 0.05
      assert (turned[-1][0] - turned[4][0]) / distance == pytest.approx(wanted, rel=0.1)
  finally:
    world.close()


def test_openpilot_keeps_its_set_speed():
  policy = OpenpilotStockPolicy.__new__(OpenpilotStockPolicy)
  policy.net = SimpleNamespace(get_inputs=lambda: [SimpleNamespace(name=n, shape=(1, 8), type='tensor(float)') for n in ('traffic_convention', 'desire')]
                               + [SimpleNamespace(name='action_t', shape=(1, 2), type='tensor(float)')],
                               get_outputs=lambda: [SimpleNamespace(name='outputs')], run=lambda *_: [np.array([[0.0, 1.5]], np.float32)])
  policy.outputs = {'action': slice(0, 2)}
  for speed, expected in ((8.0, 1.5), (12.0, 0.0), (14.0, -1.9)):
    policy.reset(None)
    policy._accel, policy._engaged = 1.5, True
    action = policy.step({'pair_yuv6': None, 'speed': speed, 'desire_id': DESIRE_NONE, 'target_speed_mps': 12.0})
    assert action.accel_mps2 == pytest.approx(expected, abs=0.01)


@needs_model
def test_openpilot_finds_the_road_and_the_speed_in_the_views():
  """The reference driver drives and the model watches. The views of 1.0.0 made it see the road 2.2 m below the camera."""
  spec = replace(STRAIGHT, max_steps=130)
  rig = OpenpilotRig(spec)
  world, driver, model = ChallengeWorld(spec, rig), OracleExpertPolicy(), OpenpilotStockPolicy()
  seen = []
  try:
    obs, done = world.reset(), False
    driver.reset(spec)
    model.reset(spec)
    while not done:
      model.step(obs)
      if obs['step'] > 100:
        lines = model.raw[model.outputs['lane_lines']][:264].reshape(4, 33, 2)[1:3, 8]  # both edges of the lane, 12 m ahead
        speed = model.raw[model.outputs['plan']][3]
        seen.append((lines[:, 1].mean(), lines[1, 0] - lines[0, 0], speed / obs['speed']))
      action = driver.step(obs)
      obs, done = world.step(action.steer_norm, action.throttle_brake)
  finally:
    world.close()
  height, width, speed_ratio = np.mean(seen, axis=0)
  assert height == pytest.approx(CAMERA_HEIGHT_M, abs=0.12)
  assert width == pytest.approx(3.5, abs=0.4)
  assert 0.95 < speed_ratio < 1.25
