"""Pedestrian crossings timed to conflict with the car: pauses, steady walkers and people who never cross.

The registered generator pauses a walker in one crossing out of three, and most of
those clear the lane with time to spare. That is too few hard cases to measure a
stop-then-go failure. This suite keeps the same worlds, cameras and weather and
changes only what the walker does. It lives outside `challenge.py` so the source
fingerprints of the registered designs stay valid.

One world setting differs. Stock terrain rises into a bank about 6 m from the lane
center, which buries anyone waiting to the right of the outer lane: a camera sees
0-40% of them, or nothing. These crossings use a wider flat shoulder, so a missed
walker is always a driving or perception failure and never a hidden one.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from openpilot.tools.e2e_sim.challenge import FAMILIES, sample_suite

FAMILY = "pedestrian_crossing"
# The world stops a walker after 2 m, which leaves them 4 m from the lane center.
# Someone who never moves again looks identical to a paused walker until they step out.
KINDS = ("pause", "stand_near", "pause", "steady", "pause", "stand_far")
FIRST_LEG_M = 2.0
NEVER = 90.0
SHOULDER_M = 18  # MetaDrive's drivable_area_extension, stock 7
# Unobstructed launch in this simulator: 5 m initial offset, about 2.8 m/s^2 up to the target speed.
START_M, LAUNCH = 5.0, 2.8


def arrival(spec, gap):
    """Seconds until an unobstructed car is `gap` meters short of the walker's line."""
    travel = spec.walker_s - START_M - gap
    ramp = spec.target_speed_mps**2 / (2 * LAUNCH)
    if travel <= ramp:
        return (2 * max(0.0, travel) / LAUNCH) ** 0.5
    return spec.target_speed_mps / LAUNCH + (travel - ramp) / spec.target_speed_mps


def suite(split, seed, count):
    """`count` crossings. Kinds repeat every six cases and sides are balanced within each kind."""
    source = [s for s in sample_suite(split, seed, count) if s.family == FAMILY]
    result = []
    for j, spec in enumerate(source):
        kind = KINDS[j % len(KINDS)]
        draw = np.random.default_rng([spec.seed, FAMILIES.index(FAMILY)])
        pause, start = 0.0, NEVER
        if kind == "pause":
            # Step out again while the car is 10-28 m away.
            leg = FIRST_LEG_M / spec.walker_speed
            restart = arrival(spec, float(draw.uniform(10.0, 28.0)))
            pause = min(float(draw.uniform(0.6, 2.6)), max(0.3, restart - leg - 0.05))
            start = max(0.05, restart - leg - pause)
        elif kind == "steady":
            start = max(0.05, arrival(spec, float(draw.uniform(16.0, 36.0))))
        elif kind == "stand_near":
            pause, start = NEVER, 0.05
        result.append(
            replace(
                spec,
                scenario_id=f"{split}-{kind.replace('_', '')}-{j:03d}",
                walker_side=1 if (j // len(KINDS) + j) % 2 else -1,
                walker_pause=round(pause, 3),
                walker_start=round(start, 3),
            )
        )
    return result


def kind_of(scenario_id):
    return scenario_id.split("-")[1]


def is_crossing(spec):
    return kind_of(spec.scenario_id) in {k.replace("_", "") for k in KINDS}
