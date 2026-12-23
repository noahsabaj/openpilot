"""Pedestrian crossings timed to conflict with the car: pauses, steady walkers and people who never cross.

In the general suite one world in seven has a walker, and a third of those pause. That is too few hard
cases to measure a stop-then-go failure. This suite keeps the same worlds and cameras and changes what the
walker does. Every kind of walker, on either side, meets each weather and light level equally often.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from openpilot.tools.e2e_sim.challenge import FAMILIES, START_M, WALKER_FIRST_LEG_M, appearance, balanced_looks, drive_time, sample_suite

FAMILY = "pedestrian_crossing"
# The world stops a walker after the first leg, which leaves them 4 m from the lane center.
# Someone who never moves again looks identical to a paused walker until they step out.
KINDS = ("pause", "stand_near", "pause", "steady", "pause", "stand_far")
NEVER = 90.0


def arrival(spec, gap):
    """Seconds until an unobstructed car is `gap` meters short of the walker's line."""
    return drive_time(spec.walker_s - START_M - gap, spec.target_speed_mps)


def suite(split, seed, count):
    """`count` crossings. Kinds repeat every six cases and sides are balanced within each kind."""
    source = [s for s in sample_suite(split, seed, count) if s.family == FAMILY]
    kinds = [KINDS[j % len(KINDS)] for j in range(count)]
    sides = [1 if (j // len(KINDS) + j) % 2 else -1 for j in range(count)]
    looks = balanced_looks(np.random.default_rng([seed, FAMILIES.index(FAMILY)]), list(zip(kinds, sides, strict=True)))
    result = []
    for j, (spec, kind) in enumerate(zip(source, kinds, strict=True)):
        draw = np.random.default_rng([spec.seed, FAMILIES.index(FAMILY)])
        pause, start = 0.0, NEVER
        if kind == "pause":
            # Step out again while the car is 10-28 m away.
            leg = WALKER_FIRST_LEG_M / spec.walker_speed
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
                walker_side=sides[j],
                walker_pause=round(pause, 3),
                walker_start=round(start, 3),
                **appearance(looks[j], draw),
            )
        )
    return result
