"""Run a registered local experiment in bounded, restartable rendering processes.

Every scenario and all its paired arms run on the same worker. Only complete
rows count as results. This entry point never chooses weights or changes timing.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from e2e_planner.causal import checksum

from .aggregate import aggregate, check_episode, read, require


def batches(specs, size, jobs):
    require(size > 0 and 1 <= jobs <= 2, "invalid batch size or worker count")
    chunks = [specs[start : start + size] for start in range(0, len(specs), size)]
    return [chunks[i::jobs] for i in range(jobs)]


def execute(folder, model, jobs, size, record):
    manifest = folder / "design.json"
    stamp = checksum(manifest)
    design = read(manifest)
    require(checksum(model) == design["checkpoint_sha256"], "model does not match the registration")
    n = len(design["scenes"])
    require(len({s["scenario_id"] for s in design["scenes"]}) == n, "repeated scene")
    require(all(s["scenario_id"].replace("-", "").isalnum() for s in design["scenes"]), "unexpected scene ID")
    queue = folder / "workers"
    queue.mkdir(exist_ok=True, parents=True)
    tasks = batches(design["scenes"], size, jobs)
    start = time.monotonic()

    def worker(worker_id):
        for group in tasks[worker_id]:
            require(checksum(manifest) == stamp, "registration changed")
            ids = [s["scenario_id"] for s in group]
            name = ids[0]
            cmd = [sys.executable, "-B", "-u", "-m", "experiments.evaluate", "run", str(folder), str(model)]
            for sid in ids:
                cmd += ["--case", sid]
            if record:
                cmd.append("--record")
            print("start", worker_id, name, len(group), "scenes", round(time.monotonic() - start, 1), "seconds", flush=True)
            with (queue / (name + ".log")).open("ab") as f:
                run = subprocess.run(cmd, env={**os.environ, "PYTHONHASHSEED": "0"}, stdout=f, stderr=subprocess.STDOUT)
            if run.returncode:
                raise RuntimeError(f"worker stopped, inspect {name}.log and resume with the same registration")
            for s in group:
                for arm in design["arms"]:
                    item = folder / "episodes" / (s["scenario_id"] + "_" + arm + ".json")
                    check_episode(read(item), s, arm, stamp, folder)
            done = len(list((folder / "episodes").glob("*.json")))
            print(
                "checked",
                worker_id,
                name,
                done,
                "/",
                n * len(design["arms"]),
                "episodes",
                round(time.monotonic() - start, 1),
                "seconds",
                flush=True,
            )

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(worker, range(jobs)))
    out = aggregate(folder)
    print("complete", out["episodes"], out["episodes_sha256"], out["pairing"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--jobs", type=int, choices=(1, 2), default=1)
    p.add_argument("--batch-size", type=int, choices=range(1, 21), default=5)
    p.add_argument("--record", action="store_true")
    args = p.parse_args()
    execute(args.folder, args.checkpoint, args.jobs, args.batch_size, args.record)
