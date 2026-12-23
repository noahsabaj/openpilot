"""Locked comparison of the crossing-trained policy with the current one, on worlds neither has seen.

Register first, then run, then score. Registration fixes the seeds, both checkpoints,
the source and the questions. Every episode counts and a missing one blocks scoring.
"""

from __future__ import annotations

import argparse
import json
import secrets
from collections import defaultdict
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from openpilot.tools.e2e_sim import lean
from openpilot.tools.e2e_sim.challenge import FAMILIES, ChallengeSpec, sample_suite
from openpilot.tools.surround_lab.rig import require

from e2e_planner.causal import checksum

from .crossings import kind_of, suite
from .evaluate import RULES, run_case, version
from .train import dump, load_policy

HOME = Path("experiments/run/crossing-test")
CROSSINGS, PER_FAMILY = 480, 20
FAILURES = ("collision", "off_road", "stop_sign_miss", "red_light_run", "timeout")
QUESTIONS = dict(
    primary="Collisions with walkers who pause and step out again: fixed minus current, paired by world.",
    general="Passes across the seven original families: fixed minus current, paired by world.",
    controls="Collisions and passes with steady walkers and people who never cross, plus added travel time past people who never cross.",
    interval="10000 paired bootstrap draws of whole worlds, stratified by walker kind or family.",
    input="Seven cameras, the same neural policy interface, no rule or teacher in the loop.",
)
SOURCES = ("crossings.py", "crossing_test.py", "simulate.py", "workers.py", "detector_server.py")


def sources():
    here = Path(__file__).parent
    return {**version(), "e2e_sim/lean.py": checksum(Path(lean.__file__)), **{f"experiments/{n}": checksum(here / n) for n in SOURCES}}


def scenes_for(seed):
    return suite("test", seed, CROSSINGS) + sample_suite("test", seed + 1, PER_FAMILY)


def register(current, fixed, seen):
    require(not (HOME / "design.json").exists(), "already registered")
    seed = secrets.randbits(48)
    scenes = scenes_for(seed)
    seeds = {s.seed for s in scenes}
    old = {s["seed"] for p in seen for s in json.loads(p.read_text())["scenes"]}
    require(len(seeds) == len(scenes) and not seeds & old and min(seeds) >= 20000, "test worlds are not all new")
    HOME.mkdir(parents=True, exist_ok=True)
    dump(
        HOME / "design.json",
        dict(
            registered_utc=datetime.now(UTC).isoformat(),
            seed=seed,
            questions=QUESTIONS,
            rules=RULES,
            models={"current": dict(path=str(current), sha256=checksum(current)), "fixed": dict(path=str(fixed), sha256=checksum(fixed))},
            source=sources(),
            scenes=[asdict(s) for s in scenes],
        ),
    )
    print("registered", checksum(HOME / "design.json"), len(scenes), "worlds", flush=True)


def design():
    plan = json.loads((HOME / "design.json").read_text())
    require(plan["source"] == sources() and plan["rules"] == RULES, "source changed after registration")
    for model in plan["models"].values():
        require(checksum(Path(model["path"])) == model["sha256"], "model changed after registration")
    scenes = [ChallengeSpec(**s) for s in plan["scenes"]]
    require(scenes == scenes_for(plan["seed"]), "worlds changed after registration")
    return plan, scenes, checksum(HOME / "design.json")


def run(jobs, part):
    from .simulate import prepare, speed_up
    from .workers import each

    plan, scenes, stamp = design()
    detector = prepare()
    policies = {name: speed_up(load_policy(Path(m["path"]))) for name, m in plan["models"].items()}

    def work(task):
        name, spec = task
        row, trace = run_case(policies[name], spec, "seven", detector)
        row.pop("luma_b64")
        dump(HOME / name / f"{spec.scenario_id}.json", dict(design=stamp, model=name, result=row, history=trace))

    # Both models drive a world on the same machine, so each pair shares one renderer.
    share, parts = part
    tasks = []
    for spec in scenes[share::parts]:
        for name in policies:
            (HOME / name).mkdir(exist_ok=True)
            if not (HOME / name / f"{spec.scenario_id}.json").exists():
                tasks.append((f"{name}-{spec.scenario_id}", (name, spec)))
    failed = each(tasks, work, jobs, HOME / "logs")
    require(not failed, "failed episodes: " + ", ".join(failed))
    print("ran", len(tasks), "episodes", flush=True)


def interval(groups, draws=10000):
    """Paired difference in percentage points with a stratified bootstrap interval."""
    rng = np.random.default_rng(20261222)
    groups = [np.asarray(g, float) for g in groups]
    total = sum(map(len, groups))
    means = sum(g[rng.integers(0, len(g), (draws, len(g)))].sum(axis=1) for g in groups) / total
    return dict(
        difference=round(100 * float(sum(g.sum() for g in groups)) / total, 2),
        low=round(100 * float(np.quantile(means, 0.025)), 2),
        high=round(100 * float(np.quantile(means, 0.975)), 2),
    )


def score():
    plan, scenes, stamp = design()
    rows = {}
    for name in plan["models"]:
        for spec in scenes:
            item = json.loads((HOME / name / f"{spec.scenario_id}.json").read_text())
            require(item["design"] == stamp and item["result"]["seed"] == spec.seed, "result from another design")
            rows[name, spec.scenario_id] = item["result"]
    groups = defaultdict(list)
    for spec in scenes[:CROSSINGS]:
        groups[kind_of(spec.scenario_id)].append(spec.scenario_id)
    for spec in scenes[CROSSINGS:]:
        groups[spec.family].append(spec.scenario_id)

    def table(ids):
        out = {}
        for name in plan["models"]:
            mine = [rows[name, i] for i in ids]
            near = [r["checks"]["pedestrian_clearance_m"] for r in mine if r["checks"].get("pedestrian_clearance_m") is not None]
            out[name] = dict(
                n=len(mine),
                passed=sum(r["full_pass"] for r in mine),
                **{k: sum(r[k] for r in mine) for k in FAILURES},
                within_1m=sum(c < 1.0 for c in near),
                closest_m=round(min(near), 3) if near else None,
                mean_seconds=round(float(np.mean([r["steps"] for r in mine if r["full_pass"]])) * 0.05, 2),
            )
        both = [i for i in ids if all(rows[n, i]["full_pass"] for n in plan["models"])]
        out["added_seconds"] = round(float(np.mean([rows["fixed", i]["steps"] - rows["current", i]["steps"] for i in both])) * 0.05, 2)
        return out

    def paired(names, key):
        return interval([[int(rows["fixed", i][key]) - int(rows["current", i][key]) for i in groups[g]] for g in names])

    kinds = [k for k in groups if k not in FAMILIES]
    controls = [k for k in kinds if k != "pause"]
    result = dict(
        design=stamp,
        primary=paired(["pause"], "collision"),
        general=paired(list(FAMILIES), "full_pass"),
        general_collisions=paired(list(FAMILIES), "collision"),
        controls=paired(controls, "full_pass"),
        groups={k: table(v) for k, v in groups.items()},
        all_crossings=table([i for k in kinds for i in groups[k]]),
        all_families=table([i for k in FAMILIES for i in groups[k]]),
        fixed_failures=[dict(id=i, **{k: r[k] for k in FAILURES}) for (n, i), r in rows.items() if n == "fixed" and not r["full_pass"]],
        newly_failed=[i for g in groups.values() for i in g if rows["current", i]["full_pass"] and not rows["fixed", i]["full_pass"]],
    )
    dump(HOME / "results.json", result)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "run", "score"))
    parser.add_argument("--current", type=Path, default=Path("experiments/run/road/road_r2.pt"))
    parser.add_argument("--fixed", type=Path)
    parser.add_argument("--seen", type=Path, nargs="*", default=[Path("experiments/run/holdout/design.json")])
    parser.add_argument("--jobs", type=int, default=12)
    parser.add_argument("--part", type=int, nargs=2, default=(0, 1), metavar=("SHARE", "PARTS"))
    a = parser.parse_args()
    if a.action == "register":
        register(a.current, a.fixed, a.seen)
    elif a.action == "run":
        run(a.jobs, a.part)
    else:
        score()
