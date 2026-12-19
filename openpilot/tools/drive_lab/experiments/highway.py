"""Paired development replay, same frozen weights with and without road-relative projection."""

import json
import random
from pathlib import Path

import numpy as np
import torch

from e2e_planner.causal import checksum
from e2e_planner.train_dagger import (
    E2ENeuralPolicy,
    E2EUrbanPlanner,
    build_eval25,
    eval_e2e_on_eval25,
)


def evaluate(folder):
    torch.set_num_threads(1)
    runs = []
    specs = {s.scenario_id: s for s in build_eval25()}
    for j in (2, 3):
        path = Path(f"e2e_planner/ckpt_dagger_r{j}.pt")
        net = E2EUrbanPlanner()
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["state_dict"])
        for case_id in ("H01", "H00", "H02", "H03", "H04"):
            spec = specs[case_id]
            for g in ("legacy", "route"):
                random.seed(spec.seed)
                np.random.seed(spec.seed)
                torch.manual_seed(spec.seed)
                pol = E2ENeuralPolicy(net, f"R{j}:{g}", geometry=g)
                [data] = eval_e2e_on_eval25(pol, [spec])
                runs.append({**data, "sha256": checksum(path)})
                print(
                    j,
                    case_id,
                    g,
                    "PASS" if data["full_pass"] else [k for k in ("collision", "off_road", "timeout") if data[k]],
                    data["steps"],
                    data["route_completion_pct"],
                    flush=True,
                )
                (folder / "highway.json").write_text(json.dumps(runs, indent=2) + "\n")


if __name__ == "__main__":
    evaluate(Path("experiments/run"))
