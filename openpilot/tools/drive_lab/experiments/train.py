"""Causal initialization, route-relative DAgger. All imagery and actions remain in simulation."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import torch
from openpilot.tools.e2e_sim import VERSION
from openpilot.tools.e2e_sim.challenge import ChallengeWorld, sample_suite
from openpilot.tools.e2e_sim.route import ROAD_DIM
from openpilot.tools.e2e_sim.sensors import FixedRig
from openpilot.tools.surround_lab.rig import require

from e2e_planner.causal import checksum
from e2e_planner.train_dagger import (
    CKPT_OFFLINE,
    E2ENeuralPolicy,
    E2EUrbanPlanner,
    collect_dagger_rollouts,
    load_real_av2_cotrain,
    merge_buffers,
    train_round,
)

from .versions import require_current, simulator

SEED = 410320
SCHEDULE = [(5, 1.0, 26, 0.0012), (4, 0.25, 20, 0.0007), (4, 0.10, 20, 0.0004), (4, 0.0, 20, 0.0002)]
STORE = Path("experiments/run/road")


def init_model():
    model = E2EUrbanPlanner(bev_dim=ROAD_DIM)
    state = torch.load(CKPT_OFFLINE, weights_only=True, map_location="cpu")["state_dict"]
    k = "bev_enc.phi.0.weight"
    state[k] = torch.nn.functional.pad(state[k], (0, ROAD_DIM - state[k].shape[1]))
    model.load_state_dict(state)
    return model


def route_spacing(checkpoint):
    """Simulator 1.0.0 measured from route points 1.94-2 m apart, so a network trained there still needs that. Later ones are exact."""
    return 1.97 if simulator(checkpoint) == "1.0.0" else None


def load_policy(path):
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    if checkpoint["input_dim"] != ROAD_DIM:
        raise ValueError("wrong encoder")
    model = E2EUrbanPlanner(bev_dim=ROAD_DIM)
    model.load_state_dict(checkpoint["state_dict"])
    return E2ENeuralPolicy(model, name="road_r" + str(checkpoint["round"]), route_spacing=route_spacing(checkpoint))


def world(spec):
    return ChallengeWorld(spec, rig=FixedRig(spec, size=(256, 128), ring=False))


def dump(path, value):
    tmp = path.with_suffix(".new")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def lock(path, plan):
    """Save what a training run uses. A run that is resumed must use the same."""
    if path.exists():
        saved = json.loads(path.read_text())
        require_current(saved, str(path))
        require(saved == json.loads(json.dumps(plan)), f"{path}: inputs changed, use a new run directory")
    else:
        dump(path, plan)


def train(store, until):
    store.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    model = init_model()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    av2 = load_real_av2_cotrain()
    suite = sample_suite("train", SEED, sum(item[0] for item in SCHEDULE))
    manifest = dict(
        simulator=VERSION,
        seed=SEED,
        schedule=SCHEDULE,
        initial_sha256=checksum(CKPT_OFFLINE),
        frames=len(av2["route"]),
        scenes=[asdict(s) for s in suite],
    )
    lock(store / "train.json", manifest)
    buffers = []
    first = 0
    print("DAgger", device, len(suite), len(av2["route"]), len(set(s.seed for s in suite)), flush=True)
    for idx, (n, beta, epochs, lr) in enumerate(SCHEDULE[: until + 1]):
        start = time.monotonic()
        out = store / f"road_r{idx}.pt"
        report = out.with_suffix(".json")
        student = E2ENeuralPolicy(model, name="collect")
        paths = []
        for number, s in enumerate(suite[first : first + 7 * n], first):
            path = store / f"scene_{number:03d}.npz"
            paths.append(path)
            if not path.exists():
                random.seed(s.seed)
                np.random.seed(s.seed)
                torch.manual_seed(s.seed)
                buf = collect_dagger_rollouts([s], student, beta, np.random.default_rng(s.seed), world_factory=world)
                tmp = path.with_suffix(".partial.npz")
                np.savez_compressed(tmp, **buf)
                tmp.replace(path)
                print("collected", idx, number, s.family, len(buf["acc"]), round(time.monotonic() - start, 1), flush=True)
            with np.load(path, allow_pickle=False) as archive:
                buffers.append(dict(archive))
        first += 7 * n
        digest = hashlib.sha256("".join(checksum(p) for p in paths).encode()).hexdigest()
        prev = checksum(store / f"road_r{idx - 1}.pt") if idx else checksum(CKPT_OFFLINE)
        if out.exists() and report.exists():
            stats = json.loads(report.read_text())
            if (digest, prev, checksum(out)) != (stats["buffer_sha256"], stats["parent_sha256"], stats["sha256"]):
                raise ValueError("training chain changed")
            model.load_state_dict(torch.load(out, weights_only=True, map_location="cpu")["state_dict"])
            continue
        torch.manual_seed(SEED + idx)
        merged = merge_buffers(buffers)
        total = len(merged["curv"])
        print("training", idx, total, epochs, flush=True)
        loss = train_round(model, merged, av2, epochs=epochs, lr=lr, device=device, seed=SEED + idx)
        if not np.isfinite(list(loss.values())).all():
            raise ArithmeticError("invalid training loss")
        del merged
        tmp = out.with_suffix(".new")
        torch.save(
            dict(
                state_dict={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                input_dim=ROAD_DIM,
                simulator=VERSION,
                round=idx,
                samples=total,
                initial_sha256=manifest["initial_sha256"],
                beta=beta,
            ),
            tmp,
        )
        tmp.replace(out)
        stats = dict(
            round=idx,
            sim_frames=total,
            episodes=first,
            elapsed_s=round(time.monotonic() - start, 2),
            beta=beta,
            sha256=checksum(out),
            buffer_sha256=digest,
            parent_sha256=prev,
            **loss,
        )
        dump(report, stats)
        print("trained", stats, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--store", type=Path, default=STORE)
    parser.add_argument("--until", type=int, choices=range(len(SCHEDULE)), default=3)
    opts = parser.parse_args()
    train(opts.store, opts.until)
