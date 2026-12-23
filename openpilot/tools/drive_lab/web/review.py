"""Bundle verified local data for an offline browser. No network requests or untrusted HTML."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
from pathlib import Path

from e2e_planner.causal import checksum
from experiments.aggregate import (
    LABELS_1_0_0,
    TITLES,
    aggregate,
    check_episode,
    comparison,
    summarize,
)

WORK = Path(__file__).absolute().parents[1]
SITE = WORK / "openpilot/openpilot/tools/trajectory_lab/site"
OUT = (WORK / "../../outputs/Drive-Lab").resolve()
REPORTS = OUT / "results"
EXPERIMENTS = WORK / "experiments/run"
REVIEW = REPORTS / "review"


def read(p):
    return json.loads(p.read_text())


def place(source, target):
    """Publish a site file under a second name instead of a second copy. The viewer refuses symbolic links."""
    target.unlink(missing_ok=True)
    try:
        os.link(source, target)
    except OSError:  # another disk
        shutil.copy2(source, target)


def publish_folder(source, target):
    for p in source.iterdir():
        if p.is_file() and not p.name.startswith("."):
            place(p, target / p.name)


def partial():
    root = EXPERIMENTS / "screen/road_r0/legacy"
    cfg = read(root / "design.json")
    spec = {s["scenario_id"]: s for s in cfg["scenes"]}
    stamp = checksum(root / "design.json")
    rows = {a: [] for a in cfg["arms"]}
    for a in rows:
        for sid in ("H00", "H01"):
            d = read(root / "episodes" / f"{sid}_{a}.json")
            check_episode(d, spec[sid], a, stamp, root)
            d.pop("luma_b64")
            rows[a].append(d)
    return root, dict(
        split="legacy",
        checkpoint=cfg["model"],
        cases=2,
        episodes=4,
        rows=rows,
        pairs=dict(seven_minus_sim=comparison(rows["seven"], rows["sim"])),
        overall={k: summarize(r) for k, r in rows.items()},
    )


def publish(draft, primary_only=False):
    REVIEW.mkdir(exist_ok=True, parents=True)
    if draft:
        folder, report = partial()
        legacy = report["rows"]
        scores = None
    else:
        folder = EXPERIMENTS / "holdout"
        report = aggregate(folder)
        if report["cases"] < 140 or report["split"] != "test" or report["episodes"] != 4 * report["cases"]:
            raise ValueError("test run not complete")
        if primary_only:
            folder_old = EXPERIMENTS / "legacy"
            legacy = {a: [] for a in ("sim", "seven")}
            stamp = checksum(folder_old / "design.json")
            for spec in read(folder_old / "design.json")["scenes"]:
                sid = spec["scenario_id"]
                if sid not in ("H00", "H01"):
                    continue
                for a in legacy:
                    row = read(folder_old / "episodes" / f"{sid}_{a}.json")
                    check_episode(row, spec, a, stamp, folder_old)
                    legacy[a].append(row)
            if any(len(v) != 2 for v in legacy.values()):
                raise ValueError("missing highway replays")
        else:
            legacy = aggregate(EXPERIMENTS / "legacy")["rows"]
        scores = read(EXPERIMENTS / "qualification/selection.json")
        if scores["sha256"] != report["checkpoint_sha256"]:
            raise ValueError("wrong selected checkpoint")
        if not all(x["policy"] == report["rows"]["seven"][0]["policy"] for a in legacy for x in legacy[a]):
            raise ValueError("legacy model mismatch")
    traces = {}
    rows = {}
    media = []
    for a, entries in report["rows"].items():
        compact = []
        for e in entries:
            name = e["scenario_id"] + "_" + a
            src = read(folder / "traces" / (name + ".json"))
            traces[name] = [[step[0], step[1], step[4], step[6], step[7]] for step in src["samples"]]
            compact.append(
                {
                    k: e[k]
                    for k in (
                        "arm",
                        "scenario_id",
                        "seed",
                        "family",
                        "steps",
                        "full_pass",
                        "collision",
                        "red_light_run",
                        "off_road",
                        "stop_sign_miss",
                        "timeout",
                        "weather",
                        "route_completion_pct",
                        "estimated_lead_min_m",
                        "checks",
                    )
                }
            )
            if "video" in e:
                path = folder / "media" / e["video"]
                dest = OUT / "media" / "holdout" / e["video"]
                dest.parent.mkdir(parents=True, exist_ok=True)
                if not dest.exists() or checksum(dest) != checksum(path):
                    shutil.copyfile(path, dest)
                media.append(dict(sid=e["scenario_id"], family=e["family"], file=dest.name, passed=e["full_pass"]))
        rows[a] = compact
    if not draft and len(media) != 7:
        raise ValueError("missing recorded trials")
    av = read(REPORTS / "surround/depth/test_continuous.json")
    small = read(REPORTS / "surround/depth/test_sparse.json")
    roster = read(REPORTS / "provenance/snapshot.json")
    shadow = read(REPORTS / "shadow/shadow-report.json")
    hardware = read(REPORTS / "forester/passive-corpus.json")
    legacy_rows = {
        k: [
            {f: x[f] for f in ("scenario_id", "full_pass", "collision", "timeout", "steps", "route_completion_pct")}
            for x in v
            if x["scenario_id"] in ("H00", "H01")
        ]
        for k, v in legacy.items()
    }
    frusta = {}
    for manifest in (WORK / "study/rings_continuous").glob("R*/rig.json"):
        geometry = {}
        for cam in read(manifest)["cameras"]:
            r = cam["vehicle_from_camera"]
            azimuth = math.degrees(math.atan2(-r[1][2], r[0][2]))
            field = 2 * math.degrees(math.atan(cam["width"] / (2 * cam["K"][0][0])))
            geometry[cam["role"]] = [round(azimuth, 3), round(field, 3)]
        frusta[manifest.parent.name] = geometry
    dataset = dict(
        frusta=frusta,
        draft=draft,
        primaryOnly=primary_only,
        checkpoint=report["checkpoint"],
        counts=[report["cases"], report["episodes"]],
        arms=TITLES,
        families=LABELS_1_0_0,
        overall=report["overall"],
        pairs=report["pairs"],
        rows=rows,
        legacy=legacy_rows,
        media=media,
        traces=traces,
        depth=av["metrics"],
        depthPairs=av["paired"],
        sparse=small["metrics"],
        sectors=read(REPORTS / "surround/depth/sectors.json")["sectors"],
        vehicle=hardware,
        snapshot=roster,
        shadow={k: shadow[k] for k in ("total_events", "brake_disagree_n", "bev_alert_clips", "bev_available")},
        method=scores,
        conditions=read(REPORTS / "sim/conditions/results.json")["stats"]
        if (REPORTS / "sim/conditions/results.json").exists()
        else None,
        rechecks=(REPORTS / "sim/diagnostics/results.json").exists(),
        incident=[dict(t=r["t"], tracks=r["tracks"]) for r in read(REPORTS / "sim/diagnostics/pedestrian-replay.json")["rows"]]
        if (REPORTS / "sim/diagnostics/results.json").exists()
        else [],
        forecasts=read(REPORTS / "provenance/forecast-audit.json")["scores"],
        residual=read(REPORTS / "provenance/residual.json")["regression"],
        additional=read(REPORTS / "provenance/additional-forecasts.json")
        if (REPORTS / "provenance/additional-forecasts.json").is_file()
        else None,
        study="MetaDrive 0.5.0",
    )
    js = "const researchData = " + json.dumps(dataset, allow_nan=False, separators=(",", ":")) + ";\n"
    (REVIEW / "study.js").write_text(js)
    publish_folder(SITE / "review", REVIEW)
    if not draft:
        publish_folder(SITE, OUT)
    print("review", report["cases"], "cases", len(js), "bytes", len(media), "local clips")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draft", action="store_true", help="Render the two completed highway development cases for layout QA")
    parser.add_argument(
        "--primary-only",
        action="store_true",
        help="Publish the completed 140-scene benchmark and verified highway pair before the broader legacy replay concludes",
    )
    opts = parser.parse_args()
    if opts.draft and opts.primary_only:
        parser.error("Choose a single publication mode")
    publish(opts.draft, opts.primary_only)
