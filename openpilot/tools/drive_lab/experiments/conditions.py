"""Independent post-study lighting and weather experiment. No holdout result is replaced.

Run the locked neural network under all six exposure/weather combinations for
each of 12 fresh turn scenarios and 12 fresh pedestrian scenarios. The case,
actors, speed, host motion interface and model stay fixed within each block.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import secrets
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from openpilot.tools.e2e_sim.challenge import ChallengeSpec, sample_suite
from openpilot.tools.surround_lab.detector import Detector

from e2e_planner.causal import checksum

from .aggregate import check_episode, read, require, summarize
from .evaluate import RULES, WEIGHTS, run_case, version
from .train import dump, load_policy

RUN = Path("experiments/run")
ROOT = RUN / "conditions"
REPORT = Path("../../outputs/Drive-Lab/results/sim/conditions")
FAMILIES = ("urban_route_turns", "pedestrian_crossing")
CELLS = tuple(itertools.product((0.52, 1.0), ("clear", "haze", "rain")))
META = ROOT / "protocol.json"


def generate(seed, excluded):
    templates = sample_suite("test", seed, 24)
    rng = np.random.default_rng(seed)
    blocks = []
    for i, fam in enumerate(FAMILIES):
        items = [s for s in templates if s.family == fam and s.seed not in excluded]
        # Counterbalance direction and keep every variant of the same scene.
        for j in range(2):
            if i == 0:
                subset = [s for s in items if s.turn_cmd == ("left", "right")[j]]
            else:
                subset = [s for s in items if s.walker_side == (-1, 1)[j]]
            for k, s in enumerate(subset[:6]):
                base = f"B{i}{j}{k}"
                level = round(float(rng.uniform(0.38, 0.93)), 3)
                variants = []
                for cell_index in rng.permutation(len(CELLS)):
                    exposure, weather = CELLS[cell_index]
                    spec = replace(
                        s,
                        scenario_id=f"{base}-{int(cell_index)}",
                        exposure=exposure,
                        weather=weather,
                        severity=level if weather != "clear" else 0.0,
                    )
                    variants.append(asdict(spec))
                blocks.append(dict(id=base, variants=variants))
    require(len(blocks) == 24 and len({b["variants"][0]["seed"] for b in blocks}) == 24, "insufficient templates")
    rng.shuffle(blocks)
    return blocks


def register():
    main = read(RUN / "holdout/design.json")
    selected = read(RUN / "qualification/selection.json")
    excluded = {s["seed"] for s in main["scenes"]}
    seed = secrets.randbits(50)
    blocks = generate(seed, excluded)
    require(all(v["seed"] >= 20000 and v["seed"] not in excluded for b in blocks for v in b["variants"]), "overlapping world")
    require(main["source"] == version() and checksum(Path(selected["checkpoint"])) == main["checkpoint_sha256"], "changed network")
    ROOT.mkdir(exist_ok=True, parents=True)
    protocol = dict(
        registered_utc=datetime.now(timezone.utc).isoformat(),
        seed=seed,
        blocks=blocks,
        role="Exploratory follow-up prompted by failures. Does not change the registered 140-scene score or the model.",
        primary="Turn pass percentage at 0.52 exposure minus 1.0, averaged across all three image conditions, paired by scene.",
        secondary="Pedestrian outcomes, clear versus haze and rain, and timeouts at each brightness.",
        interval="10000 bootstrap draws of whole scene blocks, stratified by turn or crossing direction",
        parent=checksum(RUN / "holdout/design.json"),
        weights=selected["checkpoint"],
        weights_sha256=main["checkpoint_sha256"],
        detector_sha256=main["detector_sha256"],
        rules=RULES,
        source=version(),
        implementation=checksum(Path(__file__)),
    )
    with META.open("x") as f:
        json.dump(protocol, f, indent=2)
    print("registered", len(blocks) * 6, "trials across", len(blocks), "fresh scenes", checksum(META))


def verify():
    d = read(META)
    require(d["implementation"] == checksum(Path(__file__)) and d["source"] == version(), "study source changed")
    require(d["parent"] == checksum(RUN / "holdout/design.json") and d["rules"] == RULES, "different parent protocol")
    require(d["weights_sha256"] == checksum(Path(d["weights"])) and d["detector_sha256"] == checksum(WEIGHTS), "changed weights")
    seen = {s["seed"] for s in read(RUN / "holdout/design.json")["scenes"]}
    require(d["blocks"] == generate(d["seed"], seen), "changed scene parameters")
    return d


def execute(index):
    import cv2
    import torch

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    study = verify()
    digest = checksum(META)
    policy = load_policy(Path(study["weights"]))
    detector = Detector(WEIGHTS, 3)
    for spec in study["blocks"][index]["variants"]:
        trial = ChallengeSpec(**spec)
        stem = trial.scenario_id + "_seven.json"
        epi = ROOT / "episodes" / stem
        trace = ROOT / "traces" / stem
        if not epi.exists():
            row, samples = run_case(policy, trial, "seven", detector)
            dump(
                trace,
                dict(
                    columns=[
                        "tick",
                        "speed_mps",
                        "progress_m",
                        "route_error_m",
                        "model_accel",
                        "steering",
                        "tracks",
                        "lead_arc_m",
                        "signal_truth",
                        "decision",
                    ],
                    samples=samples,
                ),
            )
            dump(epi, dict(design=digest, trace_sha256=checksum(trace), **row))
        check_episode(read(epi), spec, "seven", digest, ROOT)
        print("checked", stem, flush=True)


def sweep():
    d = verify()
    for sub in ("episodes", "traces", "workers"):
        (ROOT / sub).mkdir(exist_ok=True)

    def worker(i):
        with (ROOT / "workers" / f"block-{i:02d}.log").open("ab") as f:
            subprocess.run(
                [sys.executable, "-B", "-u", "-m", "experiments.conditions", "block", str(i)],
                env={**os.environ, "PYTHONHASHSEED": "0"},
                stdout=f,
                stderr=subprocess.STDOUT,
                check=True,
            )
        print("verified block", i, flush=True)

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(worker, range(len(d["blocks"]))))


def effect(values):
    # First six and last six rows represent the two directions.
    require(values.shape == (12,), "direction blocks missing")
    rng = np.random.default_rng(47021)
    indices = np.column_stack([rng.integers(k, k + 6, size=(10000, 6)) for k in (0, 6)])
    draws = 100 * values[indices].mean(axis=1)
    return dict(delta_pp=round(100 * float(values.mean()), 2), paired_95pp=np.quantile(draws, [0.025, 0.975]).round(2).tolist())


def score():
    d = verify()
    digest = checksum(META)
    stats = {}
    lines = [
        "# Lighting and weather follow-up",
        "",
        "The original test coupled weather and turn direction. All rainy turns went left. That test cannot isolate the effect of rain. "
        "This separate experiment uses fresh seeds and the same locked policy. It does not replace any result in the original benchmark.",
        "",
        "We varied brightness and weather independently. Each of 12 turn scenes and 12 pedestrian scenes ran six times with seven-camera detection. "
        "Every scene had clear, hazy and rainy imagery at two brightness settings. Each family had six examples per direction. "
        "The initial configuration and traffic seed were fixed within a scene, and run order was randomized. Each run could diverge after the first action.",
        "",
        "| Scene | Exposure | Image condition | Passed | Collision | Timeout |",
        "|---|---:|---|---:|---:|---:|",
    ]
    files = set()
    for fam in FAMILIES:
        by_condition = {cell: [] for cell in CELLS}
        pairs = []
        for block in sorted(d["blocks"], key=lambda b: b["id"]):
            if block["variants"][0]["family"] != fam:
                continue
            start = set()
            outcome = {}
            for spec in block["variants"]:
                path = ROOT / "episodes" / (spec["scenario_id"] + "_seven.json")
                files.add(path)
                observation = read(path)
                check_episode(observation, spec, "seven", digest, ROOT)
                start.add((tuple(observation["start_xy"]), observation["route_sha256"], observation["goal_m"], observation["seed"]))
                cell = (spec["exposure"], spec["weather"])
                by_condition[cell].append(observation)
                outcome[cell] = int(observation["full_pass"])
            require(len(start) == 1 and len(outcome) == 6, "mismatched scene")
            pairs.append([outcome[cell] for cell in CELLS])
        m = np.asarray(pairs, dtype=float).reshape(12, 2, 3)
        effects = {
            "dim_minus_normal": effect((m[:, 0] - m[:, 1]).mean(axis=1)),
            "rain_minus_clear": effect((m[:, :, 2] - m[:, :, 0]).mean(axis=1)),
            "haze_minus_clear": effect((m[:, :, 1] - m[:, :, 0]).mean(axis=1)),
        }
        stats[fam] = {"effects": effects, "conditions": {}}
        for (light, weather), eps in by_condition.items():
            result = summarize(eps)
            stats[fam]["conditions"][f"{light:.2f} {weather}"] = result
            title = "Turns" if fam == FAMILIES[0] else "Pedestrians"
            lines.append(
                f"| {title} | {light:.2f} | {weather} | {result['full_pass']}/12 | {result['collision']} | {result['timeout']} |"
            )
    require(len(files) == 144 and set((ROOT / "episodes").glob("*.json")) == files, "unexpected trial count")
    lines += [
        "",
        "## Paired comparisons",
        "",
        "Each difference uses the same 12 base scenes per family. The interval resamples full scene blocks 10,000 times within each direction. A zero-width interval can occur when every paired difference is identical on this small sample.",
        "",
        "| Family | Comparison | Pass difference in points | Paired 95% interval |",
        "|---|---|---:|---:|",
    ]
    for fam in FAMILIES:
        title = "Turns" if fam == FAMILIES[0] else "Pedestrians"
        for k, entry in stats[fam]["effects"].items():
            lo, hi = entry["paired_95pp"]
            lines.append(f"| {title} | {k.replace('_', ' ')} | {entry['delta_pp']:+.2f} | {lo:+.2f} to {hi:+.2f} |")
    lines += [
        "",
        "This analysis was prompted by the primary results. It measures sensitivity to synthetic image changes. Actual precipitation, tire grip, glare, and exposure control in a production vehicle can differ.",
        "",
        f"Follow-up protocol SHA-256 `{digest}`",
        "",
        "[Machine-readable results](results.json) · [Complete synthetic scene design](protocol.json)",
    ]
    REPORT.mkdir(exist_ok=True, parents=True)
    (REPORT / "protocol.json").write_bytes(META.read_bytes())
    dump(REPORT / "results.json", dict(registration=digest, primary=d["primary"], stats=stats, episodes=len(files), scenes=24))
    (REPORT / "report.md").write_text("\n".join(lines) + "\n")
    print(*lines[-11:-5], sep="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("register", "sweep", "block", "score"))
    parser.add_argument("index", type=int, nargs="?")
    opts = parser.parse_args()
    if opts.action == "block":
        execute(opts.index)
    else:
        {"register": register, "sweep": sweep, "score": score}[opts.action]()
