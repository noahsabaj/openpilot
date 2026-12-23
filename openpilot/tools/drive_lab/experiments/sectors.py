"""Post-hoc coverage breakdown for the fixed AV2 test. No fitting or threshold changes."""

import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from openpilot.tools.surround_lab import depth
from openpilot.tools.surround_lab.av2_score import LAYOUTS, sweeps
from openpilot.tools.surround_lab.bev import DEFAULT_MATCH_RADIUS, _match_points
from openpilot.tools.surround_lab.rig import load_rig, require

from .depth_bench import AV2_GROUND_Z, layout, read, version

# Meters from the car center: how far behind and ahead, then the distance to either side.
NEAR_X = (-8, 2.5)
NEAR_Y = (1.6, 5.5)


def sector(x, y):
    angle = math.degrees(math.atan2(y, x))
    return "front" if abs(angle) <= 60.0 else ("rear" if abs(angle) >= 120.0 else ("left" if angle > 0.0 else "right"))


def near_side(x, y):
    return NEAR_X[0] <= x <= NEAR_X[1] and NEAR_Y[0] <= abs(y) <= NEAR_Y[1]


def analyze():
    frozen = Path("experiments/run/depth")
    require(version() == read(frozen / "frozen.json"), "depth code changed")
    original = read(frozen / "test_continuous.json")["metrics"]
    home, det, roster = layout("test", "continuous")
    logs = []
    for key, rec in sorted(roster.items()):
        cams = load_rig(home / key / "rig.json")
        poses, labels = sweeps(Path("study/raw") / rec)
        stamps = np.asarray(sorted(labels))
        samples = read(det / key / "boxes.json")["frames"]
        counters = defaultdict(Counter)
        for pkt in samples:
            clock = max(int(p["ns"]) for p in pkt.values())
            stamp = int(stamps[np.argmin(abs(stamps - int(pkt["FRONT"]["ns"])))])
            # Analysis uses the same exposure-time pose and labels as the primary temporal study.
            R, t = poses[clock]
            observed = depth.lift(cams, pkt, ground_z=AV2_GROUND_Z)
            for name, roles in LAYOUTS.items():
                objs = depth.fuse([d for d in observed if d.roles[0] in roles])
                for tag, gate in DEFAULT_MATCH_RADIUS.items():
                    points = np.array([(R.T @ (v[-1] - t))[:2] for k, v in labels[stamp].values() if k == tag])
                    pred = np.array([[p.x, p.y] for p in objs if p.tag == tag])
                    detected = {i for i, _, _ in _match_points(points, pred, gate)}
                    for i, (x, y) in enumerate(points):
                        zones = [sector(x, y), "all"]
                        if near_side(x, y):
                            zones.append("near_side")
                        for zone in zones:
                            counters[zone][name] += int(i in detected)
                            if name == "center":
                                counters[zone]["n"] += 1
        logs.append(counters)
    rng = np.random.default_rng(1214)
    draws = rng.integers(len(logs), size=(10000, len(logs)))
    result = {}
    for zone in ("front", "left", "right", "rear", "near_side", "all"):
        vals = np.asarray([[log[zone][name] for name in ("n", *LAYOUTS)] for log in logs])
        sums = vals.sum(0)
        d = dict(zip(("n", *LAYOUTS), map(int, sums), strict=True))
        d["recall_pct"] = {k: round(100 * d[k] / d["n"], 2) for k in LAYOUTS}
        pooled = vals[draws].sum(1)
        nonempty = pooled[pooled[:, 0] > 0]
        d["seven_minus_three_95pp"] = (
            np.quantile(100 * (nonempty[:, -1] - nonempty[:, 2]) / nonempty[:, 0], [0.025, 0.975]).round(2).tolist()
        )
        result[zone] = d
        print(zone, sums, d["recall_pct"])
    for key, m in [("all_seven", "depth"), ("forward_three", "forward_depth")]:
        require(
            result["all"][key] == original[m]["matched"] and result["all"]["n"] == original[m]["observations"],
            "different pooled result",
        )
    out = Path("../../outputs/Drive-Lab/results/surround/depth")
    out.mkdir(exist_ok=True, parents=True)
    (out / "sectors.json").write_text(
        json.dumps(dict(method="exploratory, current-frame fused RGB estimates", sectors=result), indent=2) + "\n"
    )
    lines = [
        "# Where the extra views help",
        "",
        "This exploratory breakdown uses the same 500 groups and frozen detector as the continuous study. Each row compares simultaneous detections, before tracking. "
        "A sector refers to the labeled object center relative to the car. Matching thresholds are unchanged.",
        "",
        "| Sector | Labels | Center | Three forward | Forward plus rear pair | Seven cameras |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, rec in result.items():
        lines.append(
            "| "
            + name.replace("_", " ").title()
            + f" | {rec['n']:,} | "
            + " | ".join(f"{rec['recall_pct'][k]:.1f}%" for k in LAYOUTS)
            + " |"
        )
    lines.extend(
        [
            "",
            "Front and rear each span 120°. Each side spans 60°. The near-side subset overlaps the sectors and includes centers "
            f"from {-NEAR_X[0]} m behind to {NEAR_X[1]} m ahead, {NEAR_Y[0]}–{NEAR_Y[1]} m from the centerline. "
            "A box can move between sectors during replay. Results count repeated observations. Camera coverage cannot establish that a particular vehicle supplies live feeds.",
            "",
            "[Per-view counts and recording-level intervals](sectors.json) · [Main depth analysis](report.md)",
            "",
            "Derived measurements from Argoverse 2 by Argo AI, LLC under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).",
        ]
    )
    (out / "sectors.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    analyze()
