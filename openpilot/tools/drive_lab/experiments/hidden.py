"""Walkers who disappear behind a parked vehicle, and controls that look the same while they are hidden.

A person is visible beside the road, walks behind a parked van and may step out
in front of it. While hidden they are gone from the camera and, after at most 0.85 s, from
the tracker. Only what was seen earlier separates `emerge` from `empty`.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np
from metadrive.component.vehicle.vehicle_type import LVehicle
from openpilot.tools.e2e_sim.challenge import ChallengeSpec, ChallengeWorld, sample_suite
from openpilot.tools.e2e_sim.scenarios import DT
from openpilot.tools.e2e_sim.sensors import FixedRig

from .crossings import FAMILY, LAUNCH, NEVER, SHOULDER_M, START_M, arrival

KINDS = ("emerge", "gone", "emerge", "empty", "emerge", "bystander")
VEHICLES = {"van": LVehicle}  # a longer truck hides the walker before the detector can reliably see them
WAIT_M = 10.0  # lateral waiting spot, in view past the parked vehicle until the car is close
PARKED_M = 3.5  # center of the next lane or shoulder
STAND_M = 4.0  # where someone behind the vehicle pauses
APPEAR_M = 2.8  # about where they come back into view
PATIENCE_S = 6.0  # a waiting walker steps out after this long even if the car holds back


@dataclass(frozen=True)
class HiddenSpec(ChallengeSpec):
    parked: str | None = None
    parked_gap: float = 1.2  # clear space between the vehicle's front and the walker's line
    parked_side: int = 1
    line_s: float = 0.0  # where the walker crosses, or would
    release_m: float | None = None  # a waiting walker steps out once the car is this close


def shadow_edge(distance, vehicle, gap):
    """Lateral distance beyond which a walker is visible past the vehicle's outer side."""
    size = VEHICLES[vehicle]
    outer = PARKED_M + size.DEFAULT_WIDTH / 2
    rear = distance - gap - size.DEFAULT_LENGTH
    return outer * distance / rear if rear > 0.5 else float("inf")


def suite(split, seed, count):
    """`count` scenes. Kinds repeat every six and sides are balanced within each kind."""
    names = [f.name for f in fields(ChallengeSpec)]
    result = []
    for j, base in enumerate(s for s in sample_suite(split, seed, count) if s.family == FAMILY):
        kind = KINDS[j % len(KINDS)]
        draw = np.random.default_rng([base.seed, 23])
        values = {n: getattr(base, n) for n in names}
        speed = round(float(draw.uniform(6.0, 7.5)), 3)  # a street with parked vehicles
        vehicle = str(draw.choice(sorted(VEHICLES)))
        gap = round(float(draw.uniform(1.0, 1.6)), 3)
        side = 1 if (j // len(KINDS) + j) % 2 else -1
        values.update(
            scenario_id=f"{split}-{kind}-{j:03d}", target_speed_mps=speed, walker_side=side, walker_pause=0.0, walker_start=NEVER, max_steps=760
        )
        scene = dict(parked=vehicle, parked_gap=gap, parked_side=side, line_s=base.walker_s)
        spec = HiddenSpec(**values, **scene)
        if kind in ("emerge", "gone"):
            pace = float(draw.uniform(2.0, 2.8))
            # Behind the van by the time an unslowed car is about 12 m away.
            start = arrival(spec, float(draw.uniform(11.0, 14.0))) - (WAIT_M - STAND_M) / pace
            scene["release_m"] = None if kind == "gone" else round(float(draw.uniform(6.5, 10.5)), 3)
            values.update(
                walker_speed=round(pace, 3),
                walker_start=round(max(0.05, start), 3),
                walker_pause=NEVER,
            )
        elif kind == "empty":
            values.update(walker_s=None)
        result.append(HiddenSpec(**values, **scene))
    return result


def approach(spec, t):
    """Distance to the walker's line for a car that never slows, t seconds after the start."""
    ramp = spec.target_speed_mps / LAUNCH
    travelled = LAUNCH * min(t, ramp) ** 2 / 2 + spec.target_speed_mps * max(0.0, t - ramp)
    return spec.line_s - START_M - travelled


def lateral(spec, t, released=None):
    """Unsigned distance of the walker from the lane center at time t, if they stepped out at `released`."""
    waiting = max(STAND_M, WAIT_M - max(0.0, t - spec.walker_start) * spec.walker_speed)
    if released is None or t < released:
        return waiting
    return max(-WAIT_M, STAND_M - (t - released) * spec.walker_speed)


def hidden_for(spec):
    """When an unslowed car loses sight of the walker and when they reappear, in seconds."""
    lost = released = None
    for tick in range(int(spec.max_steps)):
        t = tick * DT
        distance = approach(spec, t)
        if distance <= 0:
            return lost, None
        behind = lateral(spec, t) <= STAND_M
        if released is None and spec.release_m is not None and behind and distance <= spec.release_m:
            released = t
        y = lateral(spec, t, released)
        if released is not None and y < APPEAR_M:
            return lost, t
        inside = y < shadow_edge(distance, spec.parked, spec.parked_gap)
        lost = (t if lost is None else lost) if inside else None
    return lost, None


class HiddenWorld(ChallengeWorld):
    """`ChallengeWorld` plus an optional parked vehicle. Without one it behaves exactly like its parent."""

    latest = None

    def _setup_lights_and_npcs(self):
        super()._setup_lights_and_npcs()
        HiddenWorld.latest = self
        spec = self.spec
        self.confirmed_before_hiding = 0
        self.speed_at_line = self.released = self.behind_since = None
        if getattr(spec, "parked", None) is None:
            return
        kind = VEHICLES[spec.parked]
        center = spec.line_s - spec.parked_gap - kind.DEFAULT_LENGTH / 2
        lane, heading = self._at(center)  # MetaDrive can only create a vehicle on a lane
        config = {"show_navi_mark": False, "show_dest_mark": False}
        vehicle = self.env.engine.spawn_object(kind, vehicle_config=config, position=lane, heading=heading)
        vehicle.set_static(True)
        vehicle.set_position(self._at(center, spec.parked_side * PARKED_M)[0])
        # First in the list: scoring expects the walker last.
        self.custom_npcs.insert(0, dict(obj=vehicle, kind="parked", cur_s=center, cur_lat=spec.parked_side * PARKED_M, speed=0.0))
        if spec.walker_s is not None:
            self.custom_npcs[-1]["obj"].set_position(self._at(spec.walker_s, spec.walker_side * WAIT_M)[0])

    def _step_npcs(self, ego_s, ego_speed):
        super()._step_npcs(ego_s, ego_speed)
        spec = self.spec
        if getattr(spec, "parked", None) is None:
            return
        if self.speed_at_line is None and ego_s >= spec.line_s:
            self.speed_at_line = float(ego_speed)
        if spec.walker_s is not None:
            now = self.step_idx * DT
            if self.behind_since is None and lateral(spec, now) <= STAND_M:
                self.behind_since = now
            if self.released is None and spec.release_m is not None and self.behind_since is not None:
                if spec.line_s - ego_s <= spec.release_m or now - self.behind_since >= PATIENCE_S:
                    self.released = now
            y = lateral(spec, now, self.released)
            self.custom_npcs[-1]["obj"].set_position(self._at(spec.walker_s, spec.walker_side * y)[0])

    def _make_obs(self):
        obs = super()._make_obs()
        spec = self.spec
        if getattr(spec, "parked", None) is not None and spec.walker_s is not None:
            distance = spec.walker_s - obs["ego_s"]
            if self.released is None and distance > 0 and lateral(spec, obs["t_s"], self.released) > shadow_edge(distance, spec.parked, spec.parked_gap):
                self.confirmed_before_hiding += any(t.tag == "person" and t.confirmed for t in obs["bev_tracks"])
        return obs


def install():
    """Use these worlds and the wide visible shoulder. Call after `simulate.prepare`."""
    from . import adapt, evaluate

    if evaluate.ChallengeWorld is HiddenWorld:
        return
    evaluate.ChallengeWorld = adapt.ChallengeWorld = HiddenWorld
    configure = FixedRig.configure

    def visible(self, cfg):
        configure(self, cfg)
        if getattr(self.spec, "parked", None) is not None:
            cfg["drivable_area_extension"] = SHOULDER_M

    FixedRig.configure = visible

