"""Build a readable training and selection record from the individual immutable scenario files."""

from __future__ import annotations

import json
from pathlib import Path

from e2e_planner.causal import checksum

from .aggregate import FAILURES, aggregate, check_episode, comparison, read

RUN = Path("experiments/run")
OUTPUT = Path("../../outputs/Drive-Lab/results/sim")


def diagnostics(name):
    directory = RUN / "screen" / name / "legacy"
    config = read(directory / "design.json")
    source = checksum(directory / "design.json")
    rows = []
    for spec in config["scenes"]:
        if spec["scenario_id"] not in ("H00", "H01"):
            continue
        for arm in config["arms"]:
            row = read(directory / "episodes" / (spec["scenario_id"] + "_" + arm + ".json"))
            check_episode(row, spec, arm, source, directory)
            rows.append(
                {
                    k: row[k]
                    for k in ("arm", "steps", "scenario_id", "full_pass", "route_completion_pct", "first_brake_tick", *FAILURES)
                }
            )
    return rows


def outcome(row):
    if row["full_pass"]:
        return f"pass ({row['steps']})"
    return ", ".join(field.replace("_", " ") for field in FAILURES if row[field])


def report():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    screen = read(RUN / "screen/selection.json")
    decision = read(RUN / "qualification/selection.json")
    earlier = read(RUN / "highway.json")
    history = []
    screen_episodes = []
    used = set()
    for spec in read(RUN / "road/train.json")["scenes"] + read(RUN / "camera-training/scenes.json")["seeds"]:
        seed = spec["seed"]
        if seed >= 10000 or seed in used:
            raise ValueError("overlap in training")
        used.add(seed)
    if len(used) != 159:
        raise ValueError("incomplete training set")
    for idx in range(4):
        name = f"road_r{idx}"
        weights = RUN / "road" / (name + ".pt")
        train = read(weights.with_suffix(".json"))
        stats = aggregate(RUN / "screen" / name / "dev")
        if not stats["checkpoint_sha256"] == train["sha256"] == checksum(weights):
            raise ValueError("unverified checkpoint")
        if idx and train["parent_sha256"] != history[-1]["sha256"]:
            raise ValueError("training chain changed")
        rows = stats["rows"]["seven"]
        if screen_episodes:
            comparison(rows, screen_episodes[-1])
        screen_episodes.append(rows)
        history.append(dict(**train, development=stats["overall"]["seven"], highway=diagnostics(name)))
    base = aggregate(RUN / "qualification/base")
    adapted = aggregate(RUN / "qualification/adapted")
    paired = comparison(adapted["rows"]["seven"], base["rows"]["seven"])
    if paired != decision["comparison"]:
        raise ValueError("qualification changed")
    if set(e["seed"] for e in base["rows"]["seven"]) & {e["seed"] for e in screen_episodes[0]}:
        raise ValueError("qualification overlap")
    selected = Path(decision["checkpoint"])
    if checksum(selected) != decision["sha256"]:
        raise ValueError("selected weights changed")
    camera = read(RUN / "camera-training/camera_adapted.json")
    if camera["parent"] != screen["selected"]["sha256"]:
        raise ValueError("adaptation used a different parent")
    cohort = dict(
        training_scenarios=len(used),
        rounds=history,
        screen=screen,
        qualification=decision,
        adapted=camera,
        highway_original=earlier,
    )
    (OUTPUT / "training.json").write_text(json.dumps(cohort, indent=2, allow_nan=False) + "\n")
    lines = [
        "# How the driving checkpoint was selected",
        "",
        f"The selected model is `{selected.name}`. Its SHA-256 is `{decision['sha256']}`.",
        "",
        "The learning process used 119 simulation training seeds across four cumulative rounds. The action teacher supplied all decisions in the first round, then 25%, 10% and finally none during data collection. "
        "It always supplied the training labels. The training mix also reused 410 recorded AV2 examples. The simulator received no recorded future trajectories as inputs.",
        "",
        "## Development with camera tracks",
        "",
        screen["rule"],
        "",
        "| Round | Training scenes | Training frames | Passed / 21 | Collision | Red | Missed stop | Off route | Timeout |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in history:
        m = r["development"]
        lines.append(
            f"| {r['round']} | {r['episodes']} | {r['sim_frames']:,} | {m['full_pass']} / {m['n']} | "
            + " | ".join(str(m[k]) for k in FAILURES)
            + " |"
        )
    lines.extend(
        [
            "",
            f"Base choice was round {screen['selected']['round']}. We then created a separate candidate using 40 additional training scenes with actual camera detections. These include 24 pedestrian scenarios with variations in crossing direction, waiting and pauses. "
            "An approach-speed rule informed its training labels. Both candidates make their own neural predictions at evaluation time.",
            "",
            "## Independent development comparison",
            "",
            decision["rule"],
            "",
            "| Candidate | Passed / 28 | Collisions | Red | Missed stop | Off route | Timeout |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for key, item in decision["stats"].items():
        lines.append(f"| {key.title()} | {item['full_pass']} / {item['n']} | " + " | ".join(str(item[x]) for x in FAILURES) + " |")
    lines.extend(
        [
            "",
            f"The decision favored the {decision['chosen']} candidate. This step used a further 28 scenes absent from both training and the 21 development scenarios. The 140-case test is separate from all of these choices.",
            "",
            "## Earlier highway cases",
            "",
            "These are diagnostic replays of known cases. A pass includes the number of 50 ms ticks to the goal in parentheses. The original and route-only rows use the earlier 256 × 128 camera. The subsequent trials use the 512 × 256 rig. "
            "The original models saw privileged object positions. A new checkpoint changes the training examples and velocity representation as well as geometry. It cannot isolate a causal effect of the route encoding.",
            "",
            "| Model | Object input | H00 | H01 |",
            "|---|---|---|---|",
        ]
    )
    for name in ("R2:legacy", "R2:route", "R3:legacy", "R3:route"):
        items = {r["scenario_id"]: r for r in earlier if r["policy"] == name}
        lines.append(f"| Previous {name} | Simulator | {outcome(items['H00'])} | {outcome(items['H01'])} |")
    for record in history:
        for arm in ("sim", "seven"):
            rows = {x["scenario_id"]: x for x in record["highway"] if x["arm"] == arm}
            lines.append(
                f"| Round {record['round']} | {'Simulator' if arm == 'sim' else 'Seven cameras'} | {outcome(rows['H00'])} | {outcome(rows['H01'])} |"
            )
    lines.extend(
        [
            "",
            "The earlier H01 collision was intermittent on rerun. A passing replay does not establish that the problem has been eliminated. "
            "The test suite measures new instances within these families, including a lead vehicle that slows on curves.",
            "",
            "[Training records](training.json) · [Highway ablation](../provenance/highway-ablation.json)",
        ]
    )
    (OUTPUT / "selection.md").write_text("\n".join(lines) + "\n")
    print(
        "verified",
        len(used),
        "training scenarios, 21 common development scenes, 28 qualification scenes and selected checkpoint",
        selected.name,
    )


if __name__ == "__main__":
    report()
