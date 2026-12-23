"""The road under a scenario: the route through a MetaDrive 0.5.0 map, and the signal above the stop line."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from panda3d.core import CardMaker, NodePath

# Desire indices matching openpilot/cereal/log.capnp:enum Desire.
DESIRE_NONE = 0
DESIRE_TURN_LEFT = 1
DESIRE_TURN_RIGHT = 2
DESIRE_LC_LEFT = 3
DESIRE_LC_RIGHT = 4

DT = 0.05  # 20 Hz closed-loop control (decision_repeat=5, physics_step=0.01)
POINT_SPACING_M = 0.5
TURN_ANGLE = {'straight': 0.0, 'left': math.pi / 2, 'right': -math.pi / 2}
TURN_TOLERANCE = math.radians(30)
LIGHT_COLORS = {'red': (1.0, 0.05, 0.04, 1.0), 'yellow': (1.0, 0.85, 0.05, 1.0), 'green': (0.05, 0.95, 0.25, 1.0)}


def wrap_angle(a: float) -> float:
  return (a + math.pi) % (2.0 * math.pi) - math.pi


@dataclass(frozen=True)
class RoadPath:
  points: np.ndarray  # (N, 3) x, y, heading along the lane centers
  line_xy: np.ndarray | None  # where the route's lane meets its junction
  connector_m: float | None  # length of the route's lane through that junction


def _end_heading(lane) -> float:
  return float(lane.heading_theta_at(lane.length))


def _points(lane) -> list[tuple[float, float, float]]:
  n = max(2, math.ceil(lane.length / POINT_SPACING_M) + 1)
  return [(*map(float, lane.position(s, 0.0)), float(lane.heading_theta_at(s))) for s in np.linspace(0.0, lane.length, n)]


def plan_path(env, turn_cmd: str) -> RoadPath:
  """Follow the ego's lane through the map, making the requested turn at the first junction."""
  graph = env.current_map.road_network.graph
  lane = env.agent.navigation.current_lane
  before, node, lane_id = lane.index
  chain, visited = [lane], {(before, node)}
  line_xy = connector_m = None

  for _ in range(12):
    onward = {n: lanes for n, lanes in graph.get(node, {}).items() if lanes and (node, n) not in visited}
    branches = {n: lanes for n, lanes in onward.items() if not n.startswith('-')} or {n: lanes for n, lanes in onward.items() if n != before}
    if not branches:
      break
    heading = _end_heading(chain[-1])
    fork = len(branches) > 1 and line_xy is None
    if fork:
      error = {n: abs(wrap_angle(_end_heading(lanes[0]) - heading - TURN_ANGLE[turn_cmd])) for n, lanes in branches.items()}
    else:
      error = {n: abs(wrap_angle(float(lanes[0].heading_theta_at(0.0)) - heading)) for n, lanes in branches.items()}
    choice = min(error, key=error.get)
    if fork and error[choice] > TURN_TOLERANCE:
      raise ValueError(f'the junction has no {turn_cmd} branch')
    lane = branches[choice][min(lane_id, len(branches[choice]) - 1)]
    if fork:
      line_xy, connector_m = np.array(chain[-1].position(chain[-1].length, 0.0)), float(lane.length)
    chain.append(lane)
    visited.add((node, choice))
    before, node = node, choice

  if turn_cmd != 'straight' and line_xy is None:
    raise ValueError(f'the map has no junction to turn {turn_cmd} at')
  points = _points(chain[0])
  for lane in chain[1:]:
    points += _points(lane)[1:]
  return RoadPath(np.asarray(points), line_xy, connector_m)


class SignalBeacon:
  """High-contrast light panel above the lane, so a 512x256 image clearly resolves its color."""

  def __init__(self, engine, xy, heading: float):
    self.root = NodePath('sim_signal_beacon')
    self.root.reparentTo(engine.render)
    self.root.setPos(float(xy[0]), float(xy[1]), 4.6)
    # A card's normal points along -Y. Turn it back toward oncoming traffic.
    self.root.setHpr(math.degrees(heading) - 90.0, 0.0, 0.0)
    self._card('housing', 0.9, 0.55, 0.0).setColor(0.08, 0.08, 0.10, 1.0, 1)
    self.bulbs = [self._card('bulb', 0.55, 0.40, y) for y in (0.05, -0.05)]

  def _card(self, name, half_width, half_height, y):
    maker = CardMaker(name)
    maker.setFrame(-half_width, half_width, -half_height, half_height)
    card = self.root.attachNewNode(maker.generate())
    card.setPos(0.0, y, 0.0)
    card.setShaderOff(1)
    card.setLightOff(1)
    card.setMaterialOff(1)
    card.setTextureOff(1)
    card.setTwoSided(True)
    return card

  def show(self, state: str) -> None:
    for bulb in self.bulbs:
      bulb.setColor(*LIGHT_COLORS[state], 1)

  def remove(self) -> None:
    self.root.removeNode()
