"""Integrity checks, paired comparisons and reporting for the offline camera benchmark."""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from openpilot.tools.surround_lab.rig import require
from scipy.stats import binomtest

from e2e_planner.causal import checksum

from .versions import check_source, simulator

FAILURES = ("collision", "red_light_run", "stop_sign_miss", "off_road", "timeout")
TITLES = {
    "sim": "Simulator tracks",
    "seven": "Seven cameras",
    "forward": "Forward three",
    "front": "Front only",
}
LABELS = {
    "highway_curve": "Highway bends",
    "signal_intersection": "Signalized junctions",
    "stop_yield_cross": "Stop signs with cross traffic",
    "urban_route_turns": "Turns",
    "cutin_stopped_lead": "Stopped leads and cut-ins",
    "pedestrian_crossing": "Pedestrians",
    "bending_lead": "Braking lead on a curve",
}
# In simulator 1.0.0 all cross traffic was gone before the car came near.
LABELS_1_0_0 = {**LABELS, "stop_yield_cross": "Stop signs (cross traffic clears first)"}
# Registered designs checked on 2026-12-23 without rendering: (passes, cases) for a driver that sees no lights and no vehicles.
BLIND_DRIVER = {
    "de075a2ab7d7e0b0dbf893dbfe88ded073c169314c7f165e2b21030d1998a7cf": dict(signals=(18, 20), stops=(20, 20)),
    "190f1121e737669b9d85222ab4ec094fe0bf939c5202e1e74f27b1de17b7eae4": dict(signals=(5, 5), stops=(5, 5)),
}
STRAIGHT_TURN = "190f1121e737669b9d85222ab4ec094fe0bf939c5202e1e74f27b1de17b7eae4"


def read(path):
    return json.loads(path.read_text())


def kind_of(scenario_id):
    """The walker in a crossing or hidden-walker scene, such as test-pause-000. General scenes have the number of their family there."""
    return scenario_id.partition("-")[2].partition("-")[0]


def group_of(scene):
    """What a scene tests: the kind of walker in a crossing, the family in any other scene."""
    kind = kind_of(scene["scenario_id"])
    return kind if kind.isalpha() else scene["family"]


def quant(values):
    return round(float(np.median(values)), 3) if values else None


def summarize(rows):
    n = len(rows)
    require(n > 0, "empty sample")
    # `legacy_pass` is an older, looser stop rule that only simulator 1.0.0 recorded.
    counts = {name: sum(bool(e[name]) for e in rows) for name in (*FAILURES, "full_pass", "legacy_pass", "arrived") if name in rows[0]}
    detections = Counter()
    for row in rows:
        detections.update(row["detections"])
    mean = lambda k: round(sum(e[k] for e in rows) / n, 3)
    clearances = [e["checks"]["pedestrian_clearance_m"] for e in rows if e["checks"].get("pedestrian_clearance_m") is not None]
    return dict(
        n=n,
        **counts,
        pass_pct=round(100 * counts["full_pass"] / n, 2),
        mean_completion_pct=mean("route_completion_pct"),
        near_pedestrian_under_1m=sum(d < 1 for d in clearances),
        min_pedestrian_clearance_m=round(min(clearances), 3) if clearances else None,
        policy_median_of_medians_ms=quant([e["policy_ms"]["p50"] for e in rows]),
        perception_median_of_medians_ms=quant([e["perception_ms"]["p50"] for e in rows if e["perception_ms"]]),
        mean_wall_s=mean("wall_s"),
        ticks=sum(e["steps"] for e in rows),
        exposures=sum(e["exposures"] for e in rows),
        detections=dict(detections),
        failures=[e["scenario_id"] for e in rows if not e["full_pass"]],
    )


def comparison(a, b, outcome="full_pass"):
    """Common-random-number pairing by scenario, preserving each family size in each draw.

    With a failure as the outcome, `gained` are the worlds where only `a` had it.
    """
    require(len(a) == len(b) > 0, "bad pair size")
    diff = []
    strata = defaultdict(list)
    for x, y in zip(a, b, strict=True):
        for k in ("scenario_id", "family", "seed", "start_xy", "route_sha256", "goal_m", "weather"):
            require(x[k] == y[k], "scenario mismatch " + str(x["scenario_id"]) + " " + k)
        diff.append(int(x[outcome]) - int(y[outcome]))
        strata[x["family"]].append(diff[-1])
    rng = np.random.default_rng(331441)
    totals = np.zeros(10000)
    for values in strata.values():
        totals += rng.choice(values, (len(totals), len(values)), replace=True).sum(1)
    better, worse = diff.count(1), diff.count(-1)
    p = binomtest(better, better + worse, p=0.5).pvalue if better + worse else 1.0
    return dict(
        n=len(a),
        more_passes=better,
        fewer_passes=worse,
        delta_pp=round(100 * sum(diff) / len(diff), 3),
        paired_95pp=np.round(np.quantile(100 * totals / len(diff), [0.025, 0.975]), 3).tolist(),
        exact_two_sided_unadjusted_p=round(float(p), 6),
        collision_delta=sum(int(x["collision"]) - int(y["collision"]) for x, y in zip(a, b, strict=True)),
        gained=[x["scenario_id"] for x, d in zip(a, diff, strict=True) if d > 0],
        lost=[x["scenario_id"] for x, d in zip(a, diff, strict=True) if d < 0],
    )


def check_row(row, spec, arm, samples):
    """A result and its trace agree with the scene and with each other."""
    require(row["arm"] == arm, "wrong arm")
    for k in ("seed", "scenario_id", "family"):
        require(row[k] == spec[k], "incorrect scene")
    require(0 < row["steps"] <= spec["max_steps"], "bad episode length")
    require(row["full_pass"] == (row["arrived"] and not any(row[f] for f in FAILURES)), "invalid pass")
    require(row["timeout"] == (not row["arrived"] and not row["collision"] and not row["off_road"]), "invalid timeout")
    require(row["weather"] == spec.get("weather", "clear"), "incorrect exposure")
    cameras, stride = (1, 1) if arm == "openpilot" else (7, 4)
    require(row["exposures"] == 1 + row["steps"] // stride and len(row["captures"]) == cameras, "incomplete coverage")
    for k, n in row["captures"].items():
        require(n == (row["steps"] + 1 if k == "FRONT" else row["exposures"]), "missing frame")
    if arm in ("sim", "openpilot"):
        require(not row["detections"] and row["perception_ms"] is None, "invalid reference")
    else:
        require(len(row["detections"]) == 7 and row["perception_ms"]["p50"] > 0, "missing camera measurements")
        allowed = {"front": {"FRONT"}, "forward": {"FRONT", "FRONT_RIGHT", "FRONT_LEFT"}, "seven": set(row["detections"])}[arm]
        require(not any(n for k, n in row["detections"].items() if k not in allowed), "excluded view used")
    require([e[0] for e in samples] == list(range(0, row["steps"], 4)), "invalid trace ticks")


def check_episode(row, spec, arm, stamp, folder):
    name = spec["scenario_id"] + "_" + arm
    require(row["design"] == stamp, "wrong design")
    trace = folder / "traces" / (name + ".json")
    require(checksum(trace) == row["trace_sha256"], "changed action trace")
    check_row(row, spec, arm, read(trace)["samples"])
    if "video" in row:
        require(row["video"] == name + ".mp4" and checksum(folder / "media" / row["video"]) == row["video_sha256"], "video changed")


def aggregate(folder):
    design = read(folder / "design.json")
    check_source(design)
    stamp = checksum(folder / "design.json")
    scenes = design["scenes"]
    arms = design["arms"]
    expected = {s["scenario_id"] + "_" + arm for s in scenes for arm in arms}
    require(len({s["seed"] for s in scenes}) == len(scenes), "duplicate scene seed")
    require(len(expected) == len(scenes) * len(arms), "duplicate registration")
    require(expected == {p.stem for p in (folder / "episodes").glob("*.json")}, "missing or unexpected episodes")
    rows = {a: [] for a in arms}
    errors = []
    rgb_matches = 0
    combined = hashlib.sha256()
    for spec in scenes:
        views = []
        hashes = set()
        for arm in arms:
            name = spec["scenario_id"] + "_" + arm
            path = folder / "episodes" / (name + ".json")
            row = read(path)
            check_episode(row, spec, arm, stamp, folder)
            combined.update(checksum(path).encode())
            views.append(np.frombuffer(base64.b64decode(row.pop("luma_b64"), validate=True), np.uint8).astype(float))
            hashes.add(row["initial_rgb_sha256"])
            rows[arm].append(row)
        rgb_matches += len(hashes) == 1
        require(all(view.size == 7 * 32 * 16 for view in views), "invalid visual audit")
        errors.append(float(np.mean(np.ptp(np.stack(views), axis=0))))
    totals = {a: summarize(v) for a, v in rows.items()}
    family = {
        f: {arm: summarize([r for r in rr if r["family"] == f]) for arm, rr in rows.items()}
        for f in sorted({s["family"] for s in scenes})
    }
    weather = {
        w: {arm: summarize([r for r in rr if r["weather"] == w]) for arm, rr in rows.items()}
        for w in sorted({s.get("weather", "clear") for s in scenes})
    }
    pairs = {"seven_minus_" + k: comparison(rows["seven"], rows[k]) for k in arms if k != "seven" and "seven" in arms}
    return dict(
        **{k: design[k] for k in ("simulator",) if k in design},
        split=design["split"],
        cases=len(scenes),
        episodes=len(expected),
        checkpoint=design["model"],
        checkpoint_sha256=design["checkpoint_sha256"],
        design_sha256=stamp,
        episodes_sha256=combined.hexdigest(),
        rules=design["rules"],
        pairing=dict(
            exact_initial_rgb=rgb_matches,
            max_mean_initial_luma_spread=round(max(errors), 5),
            over_1_level=[s["scenario_id"] for s, d in zip(scenes, errors, strict=True) if d > 1.0],
        ),
        overall=totals,
        by_family=family,
        by_weather=weather,
        pairs=pairs,
        rows=rows,
    )


def markdown(report):
    h = "Unseen camera benchmark" if report["split"] == "test" else "Development replay"
    labels = LABELS_1_0_0 if simulator(report) == "1.0.0" else LABELS
    lines = [
        f"# {h}",
        "",
        f"Frozen checkpoint `{report['checkpoint']}` ran {report['episodes']} closed-loop simulations across {report['cases']} distinct scene seeds.",
        "",
        "Every run used the same navigation geometry, stop locations, speed target and ego motion interface. "
        "The simulator reference supplied noisy object positions through its own tracker. The other runs used camera detections and motion estimates. "
        "That difference includes errors in tracking, range, speed, visibility and sampling frequency.",
        "",
        report["rules"]["primary"],
        "",
        "## Completion and failures",
        "",
        "| Input | Passed | Rate | Progress | Collision | Red | Stop | Route departure | Timeout |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, d in report["overall"].items():
        lines.append(
            f"| {TITLES[k]} | {d['full_pass']}/{d['n']} | {d['pass_pct']:.1f}% | {d['mean_completion_pct']:.1f}% | "
            + " | ".join(str(d[f]) for f in FAILURES)
            + " |"
        )
    lines.extend(
        [
            "",
            "Failures can overlap. Progress is maximum distance along the route divided by the goal distance.",
            "",
            "## Paired changes with seven cameras",
            "",
            "| Reference | Pass difference in points | Paired 95% interval | Gained | Lost | Collision difference |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for k, d in report["pairs"].items():
        lo, hi = d["paired_95pp"]
        lines.append(
            f"| {TITLES[k.removeprefix('seven_minus_')]} | {d['delta_pp']:+.2f} | {lo:+.2f} to {hi:+.2f} | "
            f"{d['more_passes']} | {d['fewer_passes']} | {d['collision_delta']:+d} |"
        )
    lines.extend(
        [
            "",
            "The interval uses 10,000 draws of whole paired scenarios within each family. It describes variation among these simulated cases. "
            "The simulator comparison is primary. Camera ablations are exploratory.",
        ]
    )
    for name, key in [("Scenario family", "by_family"), ("Image conditions", "by_weather")]:
        lines.extend(
            [
                "",
                f"## {name}",
                "",
                "| " + name + " | " + " | ".join(TITLES[k] for k in report["overall"]) + " |",
                "|---|" + "---:|" * len(report["overall"]),
            ]
        )
        for group, by_arm in report[key].items():
            lines.append(
                "| "
                + labels.get(group, group.title())
                + " | "
                + " | ".join(f"{x['full_pass']}/{x['n']}" for x in by_arm.values())
                + " |"
            )
        if key == "by_family" and (blind := BLIND_DRIVER.get(report["design_sha256"])):
            lines.extend(
                [
                    "",
                    f"Note of 2026-12-23. A reference driver that ignores lights and other vehicles passed {blind['signals'][0]} of {blind['signals'][1]} signal cases "
                    f"and {blind['stops'][0]} of {blind['stops'][1]} stop-sign cases. Most lights turn green, and all scripted cross traffic clears, before the car arrives. "
                    "These rows say little about obeying a red light and nothing about yielding to cross traffic.",
                ]
            )
            if report["design_sha256"] == STRAIGHT_TURN:
                lines.append("T04 is counted as a turn, but its map has no left branch and the route goes straight. The family has four real turns.")
    p = report["pairing"]
    lines.extend(
        [
            "",
            "## Reproducibility and limits",
            "",
            f"Every paired route, initial position and goal matched. {p['exact_initial_rgb']}/{report['cases']} initial seven-view images were byte-identical. "
            f"The greatest mean spread of the downsampled initial luminance was {p['max_mean_initial_luma_spread']} on a 0–255 scale.",
            "",
            "The planner receives a wide RGB view and an upper crop at 20 simulated ticks per second. The detector runs on synchronized camera groups at 5 simulated Hz, "
            "with motion prediction between exposures. Rendering and inference can take longer than simulated time. No camera latency is injected into the simulated dynamics.",
            "",
            "Rain streaks, haze and exposure are camera effects. Tire grip stays constant. Collision and route checks are simulator approximations. "
            "The benchmark evaluates new parameter combinations in familiar families. It does not measure real-world crash risk.",
            "",
            f"Design SHA-256 `{report['design_sha256']}`",
            "",
            f"Model SHA-256 `{report['checkpoint_sha256']}`",
            "",
        ]
    )
    return "\n".join(lines)


def write_csv(path, keys, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def write(folder, out):
    report = aggregate(folder)
    out.mkdir(exist_ok=True, parents=True)
    (out / "results.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    (out / "report.md").write_text(markdown(report))
    (out / "design.json").write_bytes((folder / "design.json").read_bytes())
    keys = (
        "scenario_id",
        "seed",
        "family",
        "weather",
        "arm",
        "steps",
        "arrived",
        "full_pass",
        *FAILURES,
        "route_completion_pct",
        "first_brake_tick",
        "estimated_lead_min_m",
        "wall_s",
        "trace_sha256",
    )
    write_csv(out / "episodes.csv", keys, (r for rr in report["rows"].values() for r in rr))
    print("verified", report["episodes"], {k: v["full_pass"] for k, v in report["overall"].items()}, report["pairing"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    write(a.folder, a.out)
