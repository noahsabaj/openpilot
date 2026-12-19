"""Development-only selection, without inspecting any large randomized test outcomes."""

import argparse
import json
from pathlib import Path

from e2e_planner.causal import checksum

from .evaluate import read_design, register, run
from .train import STORE, dump

# 21 new development scenarios per round, identical instances. No eval25 result is used for ranking.
SEED = 928116
PER_FAMILY = 3
RULE = "Fewest collisions, then fewest red crossings plus stop misses, then highest passes, mean completion, earlier round."
HOME = Path("experiments/run/screen")


def screen(checkpoint):
    for group, arms in (("legacy", ["sim", "seven"]), ("dev", ["seven"])):
        folder = HOME / checkpoint.stem / group
        if not (folder / "design.json").exists():
            register(folder, checkpoint, group, per_family=PER_FAMILY, seed=SEED, arms=arms)
        run(folder, checkpoint, only=("H00", "H01") if group == "legacy" else ())


def select():
    scores = []
    for idx in range(4):
        checkpoint = STORE / f"road_r{idx}.pt"
        folder = HOME / checkpoint.stem / "dev"
        design, scenes, stamp = read_design(folder, checkpoint)
        if design["split"] != "dev" or design["seed"] != SEED or len(scenes) != 7 * PER_FAMILY:
            raise ValueError("wrong sample")
        eps = []
        for scene in scenes:
            row = json.loads((folder / "episodes" / f"{scene.scenario_id}_seven.json").read_text())
            if row["design"] != stamp or row["seed"] != scene.seed:
                raise ValueError("wrong source")
            eps.append(row)
        counts = {
            k: sum(int(row[k]) for row in eps)
            for k in ("collision", "red_light_run", "stop_sign_miss", "off_road", "timeout", "full_pass")
        }
        scores.append(
            dict(
                round=idx,
                checkpoint=checkpoint.name,
                sha256=checksum(checkpoint),
                design=stamp,
                **counts,
                n=len(eps),
                completion=round(sum(r["route_completion_pct"] for r in eps) / len(eps), 4),
            )
        )
    best = min(
        scores,
        key=lambda r: (r["collision"], r["red_light_run"] + r["stop_sign_miss"], -r["full_pass"], -r["completion"], r["round"]),
    )
    dump(HOME / "selection.json", dict(rule=RULE, selected=best, development=scores))
    print("selected", best, flush=True)
    return best


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["select", "screen"])
    parser.add_argument("--round", type=int, choices=range(4))
    a = parser.parse_args()
    if a.action == "select":
        select()
    elif a.round is None:
        parser.error("choose a round")
    else:
        screen(STORE / f"road_r{a.round}.pt")
