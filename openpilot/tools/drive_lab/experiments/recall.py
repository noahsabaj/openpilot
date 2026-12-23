"""A memory written by hand: keep an entry where a person was last seen until the car has passed it.

It reads and writes the network's own list of tracked objects, so a recorded drive and a live one are
treated by the same code. Positions there follow the road: x is distance ahead along the route, y is
the offset from it. A person who stands still therefore only moves by the distance the car travels.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from openpilot.tools.e2e_sim.route import encode_road
from openpilot.tools.surround_lab.bev import EgoTrack

TICK_S = 0.05
KEEP_S = 10.0  # longer than any walker in the scenes waits
AHEAD_M, BEHIND_M, ASIDE_M = 48.0, 2.0, 13.0  # the range `route.conflict` considers
GATE_M, WALK_MPS, GATE_MAX_M = 3.0, 2.5, 9.0  # how far someone may be from where they were last seen
SAME_M = 1.5  # two tracks this close are one person
X, Y, PERSON, MISSES, SPEED = 0, 1, 10, 14, 20  # columns of the track list, and of the route vector


@dataclass
class Entry:
    x: float
    y: float
    age_s: float = 0.0
    in_view: bool = True


class Recall:
    """Call once per tick, in order. A new drive needs a new object."""

    def __init__(self):
        self.entries = []

    def step(self, tokens, mask, route):
        """Return the track list with remembered people added. The inputs are not changed."""
        speed = max(0.0, float(route[SPEED]) * 15.0)
        for e in self.entries:
            e.x -= speed * TICK_S
            e.age_s += TICK_S
            e.in_view = False
        for row in tokens[mask & (tokens[:, PERSON] > 0.5)]:
            self.see(float(row[X]) * 45.0, float(row[Y]) * 10.0, bool(row[MISSES] == 0))
        self.entries = [e for e in self.entries if -BEHIND_M < e.x < AHEAD_M and abs(e.y) < ASIDE_M and e.age_s < KEEP_S]
        lost = sorted((e for e in self.entries if not e.in_view), key=lambda e: e.x)[: len(mask)]
        if not lost:
            return tokens, mask
        # No hits marks an entry as remembered: a confirmed track always has some.
        people = [
            EgoTrack(-1, "person", e.x, e.y, 0.0, 0.0, math.hypot(e.x, e.y), 0.0, 0.5, 0, 3, True, (), sigma_m=0.5 + e.age_s, age_s=e.age_s)
            for e in lost
        ]
        rows, _ = encode_road(people, speed)
        tokens, mask = tokens.copy(), mask.copy()
        free = [*np.flatnonzero(~mask), *np.flatnonzero(mask)[::-1]]  # the list is sorted, so its end matters least
        for row, slot in zip(rows, free[: len(lost)], strict=False):
            tokens[slot], mask[slot] = row, True
        return tokens, mask

    def see(self, x, y, observed):
        near = sorted((math.hypot(e.x - x, e.y - y), i) for i, e in enumerate(self.entries))
        for distance, i in near:
            e = self.entries[i]
            if e.in_view and distance < SAME_M:
                return
            if not e.in_view and distance < min(GATE_MAX_M, GATE_M + WALK_MPS * e.age_s):
                e.in_view = True
                if observed:  # a coasting track is a guess, so it does not move the entry
                    e.x, e.y, e.age_s = x, y, 0.0
                return
        if observed:
            self.entries.append(Entry(x, y))


def whole_drive(tokens, mask, route):
    """The track lists a live policy would have used on a recorded drive."""
    recall = Recall()
    pairs = [recall.step(t, m, r) for t, m, r in zip(tokens, mask, route, strict=True)]
    return np.stack([p[0] for p in pairs]), np.stack([p[1] for p in pairs])
