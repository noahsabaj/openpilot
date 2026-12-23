"""Final integrity audit. Fail if cohorts overlap, a run is missing, or a result differs from its evidence."""

from __future__ import annotations

import json
import subprocess
from collections import Counter
from pathlib import Path

import cv2

from e2e_planner.causal import checksum

from . import benchmark
from .aggregate import FAILURES, aggregate, check_episode, group_of, read, require
from .versions import check_source, tagged

ROOT = Path("experiments/run")
SITE = Path("../../outputs/Drive-Lab")
RESULTS = SITE / "results"


def test_cohorts():
    groups = {}

    def enroll(key, rows):
        seeds = {s["seed"] for s in rows}
        require(len(seeds) == len(rows), "repeated seed in " + key)
        for k, other in groups.items():
            require(not seeds & other, "overlapping " + k + " and " + key)
        groups[key] = seeds

    enroll("original_dagger", [{"seed": 1000 + 10 * j + i} for j in range(4) for i in range(5)])
    enroll("training", read(ROOT / "road/train.json")["scenes"])
    enroll("additional_training", read(ROOT / "camera-training/scenes.json")["seeds"])
    enroll("development", read(ROOT / "screen/road_r0/dev/design.json")["scenes"])
    for i in range(1, 4):
        require(
            {s["seed"] for s in read(ROOT / f"screen/road_r{i}/dev/design.json")["scenes"]} == groups["development"],
            "screen differed",
        )
    enroll("qualification", read(ROOT / "qualification/base/design.json")["scenes"])
    require(
        {s["seed"] for s in read(ROOT / "qualification/adapted/design.json")["scenes"]} == groups["qualification"],
        "qualification differed",
    )
    for name in ("legacy", "holdout"):
        enroll(name, read(ROOT / name / "design.json")["scenes"])
    require(min(groups["holdout"]) >= 20000 and len(groups["holdout"]) == 140, "holdout not isolated")
    for i in range(3):
        enroll(f"crossing_training_{i}", read(ROOT / f"crossing-training/round{i}/scenes.json")["scenes"])
    enroll("crossing_test", read(ROOT / "crossing-test/design.json")["scenes"])
    require(min(groups["crossing_test"]) >= 20000 and len(groups["crossing_test"]) == 620, "crossing test not isolated")
    if (ROOT / "conditions/protocol.json").exists():
        enroll("conditions", [block["variants"][0] for block in read(ROOT / "conditions/protocol.json")["blocks"]])
    if (benchmark.HOME / "design.json").exists():
        enroll("benchmark", read(benchmark.HOME / "design.json")["scenes"])
    return {k: len(v) for k, v in groups.items()}


def verify_video(p, expected):
    reader = cv2.VideoCapture(str(p))
    try:
        require(reader.isOpened(), "unreadable recording")
        facts = dict(
            width=round(reader.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=round(reader.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            fps=round(reader.get(cv2.CAP_PROP_FPS), 4),
            frames=round(reader.get(cv2.CAP_PROP_FRAME_COUNT)),
        )
        require(
            facts["width"] == 1280 and facts["height"] == 800 and facts["fps"] == 5 and facts["frames"] == expected,
            "incorrect recording",
        )
        for frame in (0, expected // 2, expected - 1):
            reader.set(cv2.CAP_PROP_POS_FRAMES, frame)
            ok, pix = reader.read()
            require(ok and pix.std() > 8.0, "invalid frame")
        return facts
    finally:
        reader.release()


def verify_crossings():
    """Recount the crossing test from its episodes. Reads files only, so it needs no simulator."""
    root = ROOT / "crossing-test"
    plan, results = read(root / "design.json"), read(root / "results.json")
    stamp = checksum(root / "design.json")
    published = RESULTS / "sim/crossings"
    check_source(plan)
    require(results["design"] == stamp == checksum(published / "design.json"), "crossing registration changed")
    require(results == read(published / "results.json"), "published crossing results differ")
    tables = {**results["groups"], "all_crossings": results["all_crossings"], "all_families": results["all_families"]}
    scenes = {s["scenario_id"]: s for s in plan["scenes"]}
    require(len(scenes) == len(plan["scenes"]), "duplicate crossing scene")
    for name, model in plan["models"].items():
        require(checksum(Path(model["path"])) == model["sha256"], "crossing model changed")
        require({p.stem for p in (root / name).glob("*.json")} == set(scenes), "missing or unexpected crossing episodes")
        totals = {group: Counter() for group in tables}
        for sid, spec in scenes.items():
            item = read(root / name / (sid + ".json"))
            row = item["result"]
            require(item["design"] == stamp and item["model"] == name, "crossing result from another design")
            require(all(row[k] == spec[k] for k in ("scenario_id", "seed", "family")), "incorrect crossing scene")
            require(row["full_pass"] == (row["arrived"] and not any(row[f] for f in FAILURES)), "invalid crossing pass")
            kind = group_of(spec)
            for group in (kind, "all_families" if kind == spec["family"] else "all_crossings"):
                totals[group].update(n=1, passed=row["full_pass"], **{k: row[k] for k in FAILURES})
        for group, count in totals.items():
            require(all(tables[group][name][k] == count[k] for k in ("n", "passed", *FAILURES)), "crossing totals differ")
    return dict(
        design=stamp,
        episodes=len(scenes) * len(plan["models"]),
        model_sha256={name: model["sha256"] for name, model in plan["models"].items()},
    )


def validate_release():
    cv2.setNumThreads(1)
    study = test_cohorts()
    chosen = read(ROOT / "qualification/selection.json")
    expected = checksum(Path(chosen["checkpoint"]))
    require(expected == chosen["sha256"], "wrong checkpoint")
    media = {}
    counts = {}
    for label in ("legacy", "holdout"):
        result = aggregate(ROOT / label)
        current = RESULTS / "sim" / label
        require(read(current / "results.json") == result, "online and recomputed report differ")
        require(result["checkpoint_sha256"] == expected, "unexpected model")
        require(result["design_sha256"] == checksum(current / "design.json"), "wrong registration")
        counts[label] = result["episodes"]
        for entry in result["rows"]["seven"]:
            if "video" not in entry:
                continue
            file = SITE / "media" / label / entry["video"]
            require(checksum(file) == entry["video_sha256"], "wrong trial video")
            media[entry["video"]] = verify_video(file, (entry["steps"] + 3) // 4)
    require(counts == {"legacy": 50, "holdout": 560} and len(media) == 7, "missing simulation results")
    ref = read(RESULTS / "provenance/snapshot.json")
    require(sum(x["cases"] for x in ref["seals"].values()) == 125, "changed historical suite")
    for name, value in ref["checkpoints"].items():
        require(checksum(Path("e2e_planner") / name) == value, "historical checkpoint changed")
    motion = read(RESULTS / "shadow/causal-verification.json")
    require(motion["unchanged_decisions"] == motion["flipped_outcomes"] == 93, "target test failed")
    exposure = read(RESULTS / "shadow/past-ring.json")
    require(
        exposure["excluded_after_decision"] == 60 and all(r["latest_age_ms"] >= 0 for r in exposure["cases"].values()),
        "future exposure",
    )
    depth = read(RESULTS / "surround/depth/test_continuous.json")
    require(depth["logs"] == 20 and depth["counts"] == {"sweeps": 500}, "missing camera groups")
    sectors = read(RESULTS / "surround/depth/sectors.json")["sectors"]
    require(sectors["all"]["all_seven"] == depth["metrics"]["depth"]["matched"], "direction mismatch")
    vehicle = read(RESULTS / "forester/passive-corpus.json")
    require(
        vehicle["control"] == "noOutput" and vehicle["transmitted_frames"] == vehicle["controls_allowed_samples"] == 0,
        "passive configuration mismatch",
    )
    require(
        not any(k in vehicle for k in ("segments_data", "carVin", "serial", "vin", "file")), "unexpected vehicle data in viewer"
    )
    require(
        vehicle["recorded_interface_modes"] == {"elm327": 30000} and vehicle["updates"]["valid"] == 299646, "recording mismatch"
    )
    extra = read(RESULTS / "provenance/additional-forecasts.json")
    require(extra["seal"]["sha256"] == checksum(ROOT / "new_roads/forecasts.json"), "forecast receipt differs")
    require(extra["seal"]["n"] + len(extra["exclusions"]) == extra["total"] == 38, "incomplete extra cases")
    web = read(ROOT / "viewer/qa-final.json")
    require(not web["issues"] and web["scenarios"] == 140 and web["videos"] == 7, "browser QA not complete")
    supplemental = {}
    continuity = ROOT / "prior-trials.json"
    if continuity.exists():
        retained = read(continuity)
        for name, sha in retained.items():
            require(
                Path(name).name == name and checksum(ROOT / "holdout/episodes" / name) == sha, "earlier trial changed after restart"
            )
        supplemental["prior_results_reverified"] = len(retained)
    if (RESULTS / "sim/diagnostics/results.json").exists():
        diag = read(RESULTS / "sim/diagnostics/results.json")
        movie = RESULTS / "sim/diagnostics/pedestrian-replay.mp4"
        require(checksum(movie) == diag["movie_sha256"] and web["diagnostic_videos"] == 1, "diagnostic media changed")
        require(len(diag["cases"]) == 4 and all(len(r["repeats"]) == 3 for r in diag["cases"]), "incomplete repeats")
        supplemental["repeats"] = 12
        supplemental["diagnostic_video"] = verify_video(movie, len(read(movie.with_suffix(".json"))["rows"]))
    if (RESULTS / "sim/conditions/results.json").exists():
        root = ROOT / "conditions"
        script = root / "protocol.json"
        exp = read(script)
        results = read(RESULTS / "sim/conditions/results.json")
        require(
            results["registration"] == checksum(script) == checksum(RESULTS / "sim/conditions/protocol.json"),
            "weather protocol changed",
        )
        require(
            exp["parent"] == checksum(ROOT / "holdout/design.json") and exp["weights_sha256"] == expected,
            "different model or parent",
        )
        check_source(exp)
        require(exp["implementation"] == tagged("experiments/conditions.py", "1.0.0"), "weather evaluation code changed")
        seeds = set()
        parent = {s["seed"] for s in read(ROOT / "holdout/design.json")["scenes"]}
        for block in exp["blocks"]:
            values = block["variants"]
            require(len(values) == 6 and len({(s["weather"], s["exposure"]) for s in values}) == 6, "missing conditions")
            require(len({s["seed"] for s in values}) == 1, "not a repeated scene")
            seeds.add(values[0]["seed"])
            for s in values:
                episode = read(root / "episodes" / (s["scenario_id"] + "_seven.json"))
                check_episode(episode, s, "seven", results["registration"], root)
        require(len(seeds) == 24 and min(seeds) >= 20000 and not seeds & parent and results["episodes"] == 144, "not independent")
        supplemental["matched_conditions"] = results["episodes"]
        supplemental["extra_seeds"] = len(seeds)
    if (benchmark.HOME / "results.json").exists():
        results = read(benchmark.HOME / "results.json")
        require(results == benchmark.tally()[0], "benchmark totals differ from the episodes")
        supplemental["benchmark_episodes"] = results["episodes"]
    payload = dict(
        supplemental=supplemental,
        crossings=verify_crossings(),
        through_commit=subprocess.check_output(["git", "-C", "openpilot", "rev-parse", "HEAD"], text=True).strip(),
        cohorts=study,
        episodes=counts,
        model_sha256=expected,
        videos=media,
        browser=web,
        road_predictions=extra["seal"]["n"],
        verified_camera_groups=depth["counts"]["sweeps"],
        recorded_inputs=sum(x["cases"] for x in ref["seals"].values()),
        controls_sent=0,
    )
    (RESULTS / "provenance/release.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    validate_release()
