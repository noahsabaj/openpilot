"""Replay fixed controls with full versus scheduled rendering. Development data only."""

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

import cv2
import numpy as np
from openpilot.tools.e2e_sim.challenge import ChallengeWorld, sample_suite
from openpilot.tools.e2e_sim.sensors import FixedRig

from .rig_schedule import ExposureRig


def render(spec, kind, n, compare=None):
    random.seed(spec.seed)
    np.random.seed(spec.seed)
    rig = kind(spec, size=(512, 256), stride=4)
    w = ChallengeWorld(spec, rig=rig, single_cam=True)
    states = []
    pictures = []
    total = changed = significant = count = 0
    worst = 0.0
    keys = []
    checks = dict()
    start = time.monotonic()
    try:
        obs = w.reset()
        ready = time.monotonic()
        for i in range(n):
            states.append([*obs["pos"], obs["heading"], obs["speed"]])
            for role, img in rig.rgb.items():
                key = (i, role.name)
                keys.append(key)
                if compare is None:
                    pictures.append(img)
                else:
                    ref = compare[len(keys) - 1]
                    diff = cv2.absdiff(ref, img)
                    err = float(diff.mean())
                    worst = max(err, worst)
                    total += diff.size
                    changed += np.count_nonzero(diff)
                    significant += np.count_nonzero(diff > 8)
                    count += int(diff.sum())
                    if i % 20 == 0:
                        checks[str(key)] = round(err, 8)
            if i + 1 >= n:
                break
            obs, done = w.step(0.007 * math.sin(i * 0.08), 0.73)
            if done:
                break
        result = dict(
            initialization_s=round(ready - start, 3),
            steps_s=round(time.monotonic() - ready, 3),
            frames=len(keys),
            ticks=len(states),
            schedule_sha256=hashlib.sha256(str(keys).encode()).hexdigest(),
            captures={r.name: q for r, q in rig.captures.items()},
        )
        if compare is not None:
            result.update(
                mean_channel_error=count / total,
                channels_changed_pct=100 * changed / total,
                channels_over_8_pct=100 * significant / total,
                worst_frame_mean_abs=worst,
            )
        return result, np.array(states), pictures
    finally:
        w.close()


def check(indices, n):
    cv2.setNumThreads(1)
    suite = sample_suite("dev", 1337, 1)
    results = []
    for i in indices:
        spec = suite[i]
        print("profiling", spec.scenario_id, flush=True)
        a, x, pictures = render(spec, FixedRig, n)
        b, y, _ = render(spec, ExposureRig, n, pictures)
        if a["schedule_sha256"] != b["schedule_sha256"] or a["captures"] != b["captures"]:
            raise ValueError("different exposures")
        if not np.allclose(x, y, rtol=0, atol=1.0e-6):
            raise ValueError("dynamics differ")
        info = dict(id=spec.scenario_id, full=a, scheduled=b, pose_difference=float(np.max(abs(x - y))))
        results.append(info)
        print(json.dumps(info), flush=True)
        del pictures
    out = Path("experiments/run/render-timing.json")
    out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cases", type=int, nargs="+")
    parser.add_argument("--ticks", type=int, default=120)
    options = parser.parse_args()
    check(options.cases, options.ticks)
