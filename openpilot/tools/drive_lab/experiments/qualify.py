"""Evaluate an extra camera-training candidate on disjoint development cases before locking the unseen benchmark."""

import argparse
import json
from pathlib import Path

from openpilot.tools.e2e_sim.challenge import sample_suite
from openpilot.tools.surround_lab.rig import require

from .adapt import EXTRA
from .aggregate import aggregate, comparison
from .evaluate import register, run
from .screen import PER_FAMILY, SEED, select
from .train import STORE, dump

ROOT = Path("experiments/run/qualification")
PER_GROUP = 4
RULE = (
    "Keep the original selection unless the adapted policy improves collisions or passes without losing any aggregate "
    "passes, increasing collisions, or increasing the combined count of missed stops and red crossings."
)


def disjoint_seed():
    used = {s.seed for s in sample_suite("dev", SEED, PER_FAMILY) + sample_suite("dev", 1337, 1)}
    for candidate in range(204851, 205200):
        if not any(s.seed in used for s in sample_suite("dev", candidate, PER_GROUP)):
            return candidate
    raise ValueError("no unused qualification seeds")


def choose(base, adapted):
    noninferior = (
        adapted["collision"] <= base["collision"]
        and adapted["full_pass"] >= base["full_pass"]
        and adapted["red_light_run"] + adapted["stop_sign_miss"] <= base["red_light_run"] + base["stop_sign_miss"]
    )
    better = adapted["collision"] < base["collision"] or adapted["full_pass"] > base["full_pass"]
    return "adapted" if noninferior and better else "base"


def qualify(jobs=1):
    selected = select()
    models = {"base": STORE / selected["checkpoint"], "adapted": EXTRA / "camera_adapted.pt"}
    require(
        json.loads(models["adapted"].with_suffix(".json").read_text())["parent"] == selected["sha256"], "wrong candidate parent"
    )
    seed = disjoint_seed()
    for name, path in models.items():
        dst = ROOT / name
        if not (dst / "design.json").exists():
            register(dst, path, "dev", per_family=PER_GROUP, seed=seed, arms=["seven"])
        registration = json.loads((dst / "design.json").read_text())
        require(
            registration["split"] == "dev"
            and registration["seed"] == seed
            and len(registration["scenes"]) == 7 * PER_GROUP
            and registration["arms"] == ["seven"],
            "different qualification cohort",
        )
    for name, path in models.items():
        if jobs == 1:
            run(ROOT / name, path)
        else:
            from .sweep import execute

            execute(ROOT / name, path, jobs=jobs, size=7, record=False)
    reports = {k: aggregate(ROOT / k) for k in models}
    metrics = {k: r["overall"]["seven"] for k, r in reports.items()}
    pair = comparison(reports["adapted"]["rows"]["seven"], reports["base"]["rows"]["seven"])
    winner = choose(**metrics)
    result = dict(
        rule=RULE,
        seed=seed,
        chosen=winner,
        checkpoint=str(models[winner]),
        sha256=reports[winner]["checkpoint_sha256"],
        stats=metrics,
        comparison=pair,
    )
    dump(ROOT / "selection.json", result)
    print("qualification", winner, result["sha256"], flush=True)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--jobs", type=int, choices=(1, 2), default=1)
    qualify(args.parse_args().jobs)
