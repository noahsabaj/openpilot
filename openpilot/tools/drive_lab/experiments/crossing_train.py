"""Teach the locked road policy to slow for people beside the lane, including those who pause and then step out.

Simulation only. The teacher writes labels during collection and never drives an
evaluated policy. The result is the same network with new weights, no added rule.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from openpilot.tools.e2e_sim import VERSION
from openpilot.tools.e2e_sim.challenge import FAMILIES, ChallengeSpec, sample_suite
from openpilot.tools.e2e_sim.route import ROAD_DIM
from openpilot.tools.surround_lab.rig import require

from e2e_planner.causal import checksum
from e2e_planner.train_dagger import load_real_av2_cotrain, merge_buffers

from .adapt import EXTRA, episode
from .crossings import FAMILY, suite
from .train import STORE, dump, load_policy, lock
from .versions import require_current

HOME = Path("experiments/run/crossing-training")
MODELS = Path("experiments/run/crossing-models")
SEED = 660417
OTHER_FAMILIES = tuple(f for f in FAMILIES if f != FAMILY)
# Teacher's share of the driving, crossings, and scenes from each other family. The other families keep
# the rest of the driving rehearsed. Five each was too few: round 0 stalled in bright left turns and round 1
# in one scene with a standing person, with one collision at a signal. Round 2 is broader and heavier on turns.
ROUNDS = (
    (0.35, 72, dict.fromkeys(OTHER_FAMILIES, 5)),
    (0.0, 72, dict.fromkeys(OTHER_FAMILIES, 5)),
    (0.0, 96, dict.fromkeys(OTHER_FAMILIES, 30) | {"urban_route_turns": 48}),
)
RATES = (2.0e-4, 1.2e-4, 1.2e-4)  # learning rate of each round
FRAMES = 200  # per episode, from round 2 on
PARENT = EXTRA / "camera_adapted.pt"


def used_seeds():
    road = {r["seed"] for r in json.loads((STORE / "train.json").read_text())["scenes"]}
    return road | {r["seed"] for r in json.loads((EXTRA / "scenes.json").read_text())["seeds"]}


def roster(index):
    """Fresh training worlds only. No development or test seed can appear: the ranges are disjoint."""
    used = used_seeds()
    for k in range(index):
        used |= {s.seed for s in roster(k)}
    _, count, wanted = ROUNDS[index]
    crossings = [s for s in suite("train", SEED + index, 2 * count) if s.seed not in used][:count]
    used |= {s.seed for s in crossings}
    others = {}
    for s in sample_suite("train", SEED + 100 + index, max(20, 2 * max(wanted.values()))):
        if s.family != FAMILY and s.seed not in used and len(others.setdefault(s.family, [])) < wanted[s.family]:
            others[s.family].append(s)
    scenes = crossings + [s for group in others.values() for s in group]
    require(len(crossings) == count and len(scenes) == count + sum(wanted.values()), "short roster")
    require(len({s.seed for s in scenes}) == len(scenes) and all(3000 <= s.seed < 10000 for s in scenes), "bad training seed")
    return scenes


def register(index):
    folder = HOME / f"round{index}"
    folder.mkdir(parents=True, exist_ok=True)
    plan = dict(simulator=VERSION, round=index, teacher_share=ROUNDS[index][0], scenes=[asdict(s) for s in roster(index)])
    lock(folder / "scenes.json", plan)


def verified(path):
    """The digest of a recorded drive, which must match the one written when it was collected."""
    digest = checksum(path)
    require(json.loads(path.with_suffix(".json").read_text())["sha256"] == digest, f"{path} changed after it was collected")
    return digest


def require_same_drive(path, scene, stamp):
    """A drive that is already recorded counts only if it is this scene in this simulator, driven by this student."""
    verified(path)
    record = json.loads(path.with_suffix(".json").read_text())
    require_current(record, str(path))
    require(record["student"] == stamp, f"{path} was collected with another student")
    require((record["seed"], record["scenario_id"]) == (scene["seed"], scene["scenario_id"]), f"{path} was collected in another scene")


def collect(index, student, jobs, part):
    """Drive every scene on this node's share of the roster. Each world gets its own forked process."""
    from .simulate import prepare, speed_up
    from .workers import each

    folder = HOME / f"round{index}"
    plan = json.loads((folder / "scenes.json").read_text())
    require_current(plan, str(folder / "scenes.json"))
    stamp = checksum(student)
    policy, detector = speed_up(load_policy(student)), prepare()
    share, parts = part

    def work(number):
        spec = ChallengeSpec(**plan["scenes"][number])
        out = folder / f"scene_{number:03d}.npz"
        buffers, row = episode(spec, detector, policy, plan["teacher_share"])
        np.savez_compressed(out, **buffers)
        dump(
            out.with_suffix(".json"),
            dict(**row, simulator=VERSION, number=number, scenario_id=spec.scenario_id, seed=spec.seed, student=stamp, sha256=checksum(out)),
        )

    tasks = []
    for number in range(len(plan["scenes"]))[share::parts]:
        done = folder / f"scene_{number:03d}.npz"
        if done.with_suffix(".json").exists():
            require_same_drive(done, plan["scenes"][number], stamp)
        else:
            tasks.append((f"scene_{number:03d}", number))
    failed = each(tasks, work, jobs, folder / "logs")
    require(not failed, "failed episodes: " + ", ".join(failed))
    print("collected", len(tasks), "episodes", flush=True)


def load(paths, rng=None, limit=None):
    result = []
    for path in paths:
        with np.load(path, allow_pickle=False) as archive:
            d = dict(archive)
        if limit is not None and len(d["acc"]) > limit:
            pick = rng.choice(len(d["acc"]), limit, replace=False)
            d = {k: v[pick] for k, v in d.items()}
        result.append(d)
    return result


def driving_loss(out, b):
    """The loss of each frame, before any weighting. Leading dimensions are free, so whole drives work too."""
    curve = F.smooth_l1_loss(out["curv_left"] * 12.0, b["curv"] * 12.0, beta=0.25, reduction="none")
    accel = F.smooth_l1_loss(out["accel_mps2"], b["acc"], beta=0.5, reduction="none")
    accel = accel * (1.0 + 1.5 * ((b["acc"] < -0.5) & (out["accel_mps2"] > b["acc"])).float())
    signal = F.cross_entropy(out["signal_logits"].flatten(0, -2), b["sig"].flatten(), reduction="none").view_as(accel)
    stop = F.binary_cross_entropy_with_logits(out["stop_logit"], b["stop"], reduction="none")
    yielding = F.binary_cross_entropy_with_logits(out["yield_logit"], b["yld"], reduction="none")
    return 1.4 * curve + 1.10 * accel + 0.30 * signal + 0.25 * stop + 0.30 * yielding


def train(model, sim, real, *, epochs, lr, device, seed, batch=128, real_batch=16):
    """`train_dagger.train_round`, with the data kept on the GPU instead of copied for every batch.

    Same losses, weights, schedule and sample order. Test: `test_crossings.TestTraining`.
    """
    model.to(device).train()
    fused = device.type == "cuda"
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2, fused=fused)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    rng = np.random.default_rng(seed)
    sim = {k: torch.from_numpy(v).to(device) for k, v in sim.items()}
    real = {k: torch.from_numpy(v).to(device) for k, v in real.items()}
    ones, zeros = torch.ones(batch, device=device), torch.zeros(batch, device=device)
    n, m = len(sim["curv"]), len(real["y_stop"])

    def losses(b, a, jitter):
        size = len(b["curv"])
        near, upper = ((b[k].float() / 255.0 * jitter).clamp(0.0, 1.0) for k in ("img_n", "img_u"))
        weight = b["w"] / b["w"].mean()
        out = model(near, upper, b["route"], bev_tokens=b["bev_tok"], bev_mask=b["bev_msk"], has_bev=ones[:size], has_scarab=zeros[:size])
        main = (weight * driving_loss(out, b)).mean()
        k = len(a["y_stop"])
        out = model(a["img_n"].float() / 255.0, a["img_u"].float() / 255.0, a["route"], has_bev=zeros[:k], has_scarab=zeros[:k])
        extra = F.binary_cross_entropy_with_logits(out["stop_logit"], a["y_stop"]) + 0.25 * F.smooth_l1_loss(out["decel_mps2"], a["y_dec"])
        return main + 0.12 * extra, main

    for _ in range(epochs):
        order = torch.from_numpy(rng.permutation(n)).to(device)
        total = torch.zeros(2, device=device)
        steps = 0
        for start in range(0, n, batch):
            pick = order[start : start + batch]
            if len(pick) < 4:
                continue
            jitter = 1.0 + (torch.rand((len(pick), 1, 1, 1), device=device) - 0.5) * 0.22
            other = torch.from_numpy(rng.integers(0, m, size=real_batch)).to(device)
            loss, main = losses({k: v[pick] for k, v in sim.items()}, {k: v[other] for k, v in real.items()}, jitter)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            total += torch.stack([loss.detach(), main.detach()])
            steps += 1
        schedule.step()
    total = (total / max(1, steps)).tolist()
    return dict(total_loss=round(total[0], 4), sim_loss=round(total[1], 4))


def fit(index, parent, out, epochs, lr):
    require(not out.exists(), "already fitted")
    for plan in (STORE / "train.json", EXTRA / "scenes.json", *(HOME / f"round{k}/scenes.json" for k in range(index + 1))):
        require_current(json.loads(plan.read_text()), str(plan))
    rng = np.random.default_rng(SEED + index)
    fresh = []
    for k in range(index + 1):
        count = len(json.loads((HOME / f"round{k}/scenes.json").read_text())["scenes"])
        paths = [HOME / f"round{k}/scene_{i:03d}.npz" for i in range(count)]
        for p in paths:
            verified(p)
        fresh += paths
    camera = [EXTRA / f"camera_{i:03d}.npz" for i in range(40)]
    road = sorted(STORE.glob("scene_*.npz"))
    families = [s["family"] for s in json.loads((STORE / "train.json").read_text())["scenes"]]
    require(len(road) == len(families) == 119, "incomplete road data")
    # The first teacher drove past anyone standing still. Those labels contradict this one.
    road = [p for p, family in zip(road, families, strict=True) if family != FAMILY]
    # Neighboring frames are nearly identical. A random share of each episode keeps every scene and fits on the GPU.
    limit = FRAMES if index >= 2 else None
    merged = merge_buffers(load(fresh, rng, limit) + load(camera, rng, limit) + load(road, rng, 150))
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(SEED + index)
    policy = load_policy(parent)
    print("fitting", len(merged["acc"]), "frames on", device, flush=True)
    start = time.monotonic()
    losses = train(policy.model, merged, load_real_av2_cotrain(), epochs=epochs, lr=lr, device=device, seed=SEED + index)
    require(np.isfinite(list(losses.values())).all(), "nonfinite loss")
    out.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu().clone() for k, v in policy.model.state_dict().items()}
    # The checkpoint appears last, so an existing one is always complete and has its record.
    partial = out.with_suffix(".partial")
    about = dict(input_dim=ROAD_DIM, simulator=VERSION, round=out.stem, samples=len(merged["acc"]), parent=checksum(parent))
    torch.save(dict(state_dict=state, **about), partial)
    record = dict(
        sha256=checksum(partial),
        parent=checksum(parent),
        frames=len(merged["acc"]),
        fresh_episodes=len(fresh),
        epochs=epochs,
        lr=lr,
        seconds=round(time.monotonic() - start, 1),
        losses=losses,
    )
    dump(out.with_suffix(".json"), record)
    partial.replace(out)
    print("fitted", record, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "collect", "fit"))
    parser.add_argument("--round", type=int, choices=range(len(ROUNDS)), required=True)
    parser.add_argument("--student", type=Path, help="default: the model of the previous round")
    parser.add_argument("--jobs", type=int, default=12)
    parser.add_argument("--part", type=int, nargs=2, default=(0, 1), metavar=("SHARE", "PARTS"))
    parser.add_argument("--out", type=Path, help="default: this round's file in crossing-models")
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--lr", type=float, help="default: the rate of the round")
    a = parser.parse_args()
    student = a.student or (MODELS / f"c{a.round - 1}.pt" if a.round else PARENT)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if a.action == "register":
        register(a.round)
    elif a.action == "collect":
        collect(a.round, student, a.jobs, a.part)
    else:
        fit(a.round, student, a.out or MODELS / f"c{a.round}.pt", a.epochs, a.lr or RATES[a.round])


if __name__ == "__main__":
    main()
