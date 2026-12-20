"""Recheck specific failures at fixed weights. Never alter selection, scoring or the primary run."""

from __future__ import annotations

import shutil
from pathlib import Path

import cv2
import torch
from openpilot.tools.e2e_sim.runner import _write_mp4_h264
from openpilot.tools.surround_lab.image_tracks import Detector

from e2e_planner.causal import checksum

from .aggregate import check_episode, read, require
from .diagnostic import diagnostic
from .evaluate import WEIGHTS, read_design, run_case
from .selection_report import outcome
from .train import dump, load_policy

ROOT = Path("experiments/run")
RECHECK = ROOT / "rechecks"
REPORT = Path("../../outputs/Drive-Lab/results/sim/diagnostics")
CASES = (("H00", "seven"), ("H01", "seven"), ("test-2-006", "seven"), ("test-2-006", "forward"))
CONFLICT = "test-5-014"


def sources(weight):
    cases = {}
    for name in ("legacy", "holdout"):
        folder = ROOT / name
        plan, scenes, stamp = read_design(folder, weight)
        for spec, item in zip(scenes, plan["scenes"], strict=True):
            cases[spec.scenario_id] = (folder, spec, item, stamp)
    return cases


def existing(cases, k, arm):
    path, _, spec, stamp = cases[k]
    item = read(path / "episodes" / (k + "_" + arm + ".json"))
    check_episode(item, spec, arm, stamp, path)
    return item


def perform():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    weight = Path(read(ROOT / "qualification/selection.json")["checkpoint"])
    cases = sources(weight)
    net = load_policy(weight)
    detector = Detector(WEIGHTS, 3)
    RECHECK.mkdir(exist_ok=True, parents=True)
    plan = RECHECK / "protocol.json"
    registry = dict(
        cases=[list(s) for s in CASES],
        repeats=3,
        diagnostic=CONFLICT,
        checkpoint=checksum(weight),
        source=checksum(Path(__file__)),
        diagnostic_code=checksum(Path("experiments/diagnostic.py")),
    )
    if plan.exists():
        require(read(plan) == registry, "recheck changed")
    else:
        dump(plan, registry)
    extra = RECHECK / "crossing"
    if not (extra / "trace.json").exists():
        diagnostic(weight, CONFLICT, extra, spec=cases[CONFLICT][1])
    for n in range(3):
        for k, arm in CASES if n % 2 == 0 else reversed(CASES):
            dst = RECHECK / f"{k}_{arm}_rep{n}.json"
            if dst.exists():
                continue
            obs, samples = run_case(net, cases[k][1], arm, detector)
            obs.pop("luma_b64")
            original = existing(cases, k, arm)
            for field in ("route_sha256", "start_xy", "goal_m", "seed", "policy"):
                require(obs[field] == original[field], "different world or model")
            dump(dst, dict(result=obs, history=samples))
            print("verified", k, arm, n, outcome(obs), obs["steps"], flush=True)
    report(cases)


def report(cases):
    REPORT.mkdir(exist_ok=True, parents=True)
    rows = []
    result = []
    for k, a in CASES:
        original = existing(cases, k, a)
        trials = [read(RECHECK / f"{k}_{a}_rep{n}.json")["result"] for n in range(3)]

        def compact(r):
            return dict(
                outcome=outcome(r),
                passed=r["full_pass"],
                steps=r["steps"],
                first_brake=r["first_brake_tick"],
                max_hold_ticks=r["checks"].get("max_hold_ticks"),
                detections=sum(r["detections"].values()),
            )

        result.append(dict(case=k, arm=a, registered=compact(original), repeats=list(map(compact, trials))))
        label = "Seven" if a == "seven" else "Forward three"
        outcomes = [outcome(x) for x in trials]
        rows.append("| " + k + " | " + label + " | " + outcome(original) + " | " + " | ".join(outcomes) + " |")
    # Read the actual primary trials separately. A repeated run can differ.
    peds = []
    for a in ("sim", "front", "forward", "seven"):
        ep = existing(cases, CONFLICT, a)
        trace = read(cases[CONFLICT][0] / "traces" / (CONFLICT + "_" + a + ".json"))["samples"]
        first = next((x[0] for x in trace if x[6] > 0), None)
        peds.append(
            dict(
                arm=a,
                outcome=outcome(ep),
                first_confirmed_tick=first,
                first_brake_tick=ep["first_brake_tick"],
                final_sample_speed=trace[-1][1],
                last_tick=trace[-1][0],
                steps=ep["steps"],
            )
        )
    record = read(RECHECK / "crossing/trace.json")
    frames = sorted((RECHECK / "crossing").glob("*.jpg"))
    require(len(frames) == len(record["rows"]), "missing inspection image")
    movie = REPORT / "pedestrian-replay.mp4"
    _write_mp4_h264([cv2.imread(str(f)) for f in frames], movie, fps=5)
    shutil.copyfile(RECHECK / "crossing/trace.json", REPORT / "pedestrian-replay.json")
    turn_failures = []
    for key in sorted(k for k in cases if k.startswith("test-3-")):
        seven = existing(cases, key, "seven")
        if not seven["timeout"]:
            continue
        trace = read(cases[key][0] / "traces" / (key + "_seven.json"))["samples"]
        tail = [s for s in trace if s[0] >= seven["steps"] - 100]
        spec = cases[key][1]
        turn_failures.append(
            dict(
                case=key,
                turn=spec.turn_cmd,
                weather=spec.weather,
                exposure=spec.exposure,
                speed_last_5s_max=max(s[1] for s in tail),
                reference_timeout=existing(cases, key, "sim")["timeout"],
            )
        )
    stops = {}
    for a in ("sim", "front", "forward", "seven"):
        row = existing(cases, "test-2-006", a)
        stops[a] = dict(
            hold_ticks=row["checks"]["max_hold_ticks"],
            detections=sum(row["detections"].values()),
            track_counts=row["state_counts"],
            legacy_pass=row["legacy_pass"],
        )
    lines = [
        "# Replaying the misses",
        "",
        "This is a post-study diagnostic. The original 560 outcomes stay in the benchmark unchanged. The repeats use the same frozen model, scene specifications and detector. They test reproducibility on selected cases, not the population frequency of failures.",
        "",
        "## Pedestrian crossing · test-5-014",
        "",
        "The simulated pedestrian entered from the right, paused and continued. All three camera configurations registered a collision after 132 ticks (6.6 s). "
        "The simulator-track reference reached its goal. A confirmed track is a history of measurements, not proof of a correct crossing estimate.",
        "",
        "| Input | First sampled confirmed track | First requested acceleration below −1 m/s² | Outcome |",
        "|---|---:|---:|---|",
    ]

    def seconds(t):
        return "None" if t is None else f"{t / 20:.2f} s"

    for p in peds:
        lines.append(f"| {p['arm']} | {seconds(p['first_confirmed_tick'])} | {seconds(p['first_brake_tick'])} | {p['outcome']} |")
    lines += [
        "",
        f"The seven-camera trace still showed {peds[-1]['final_sample_speed']:.2f} m/s at {seconds(peds[-1]['last_tick'])}. The simulator reported contact. The independent disc-to-rectangle estimate came within about 1.3 cm. Its sampled geometry and the simulator collision flag are separate measurements.",
        "",
        f"The [instrumented replay](pedestrian-replay.mp4) was recorded afterward. It ran {record['steps']} ticks and {'also registered a collision' if record['violations']['collision'] else 'did not register a collision'}. [Replay measurements](pedestrian-replay.json) include actor positions only as scoring annotations after prediction.",
        "",
        "## Stop dwell · test-2-006",
        "",
        "The seven-camera version held below the configured speed for eight consecutive ticks (0.4 s). Both restricted views reached ten (0.5 s), and the simulator reference reached fourteen (0.7 s). "
        "There were zero detector boxes in every image arm and zero confirmed tracks in any arm. There is no evidence here that an extra camera object caused this two-tick difference. The original, looser stop rule counted all four as passes.",
        "",
        "## Turns",
        "",
        "The five turn timeouts finished almost stationary. Four occurred on rainy left turns and one on a clear right turn. All five used a low brightness setting. The original design coupled weather and turn direction. The separate [lighting study](../conditions/report.md) varies those factors independently.",
        "",
        "| Case | Turn | Weather | Exposure | Maximum sampled speed in last 5 s | Simulator timeout |",
        "|---|---|---|---:|---:|---|",
    ]
    for x in turn_failures:
        lines.append(
            f"| {x['case']} | {x['turn']} | {x['weather']} | {x['exposure']} | {x['speed_last_5s_max']:.3f} m/s | {'yes' if x['reference_timeout'] else 'no'} |"
        )
    lines += [
        "",
        "## Repeatability",
        "",
        "The two original highway cases use the same checkpoint as the primary test. The first column is the registered 25-case replay for H00 and H01 and the registered 140-case run for the stop. "
        "The next columns are three independent reruns. Numbers in parentheses are 50 ms ticks to the goal. The renderer is not bit-exact across processes.",
        "",
        "| Case | Object input | Registered | Repeat 1 | Repeat 2 | Repeat 3 |",
        "|---|---|---|---|---|---|",
        *rows,
        "",
        "During development this same selected checkpoint also timed out at 98.7% on H01. A favorable replay does not establish stable behavior.",
        "",
        "[Diagnostic records](results.json) · [Original benchmark](../holdout/report.md)",
    ]
    dump(
        REPORT / "results.json",
        dict(
            method="Retrospective diagnostics, excluded from scores",
            cases=result,
            pedestrian=peds,
            stop=stops,
            turn_timeouts=turn_failures,
            movie_sha256=checksum(movie),
        ),
    )
    (REPORT / "report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    perform()
