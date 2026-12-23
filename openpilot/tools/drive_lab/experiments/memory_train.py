"""Train the driver with a learned memory, with none, and with a hand-written one, on the same drives. Plan and predictions: MEMORY.md.

Simulation only. A teacher writes labels during collection and never drives an evaluated model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from openpilot.tools.e2e_sim import VERSION
from openpilot.tools.e2e_sim.challenge import FAMILIES, ChallengeSpec, sample_suite
from openpilot.tools.e2e_sim.policies import _accel_to_throttle_brake, encode_route_vec
from openpilot.tools.e2e_sim.route import RoadTracks, encode_road
from openpilot.tools.e2e_sim.sensors import FixedRig
from openpilot.tools.surround_lab.bev import EgoTrack
from openpilot.tools.surround_lab.rig import require

from e2e_planner.causal import checksum
from e2e_planner.train_dagger import LIGHT_TO_IDX, load_real_av2_cotrain, obs_to_img_tensors

from . import evaluate, hidden
from .adapt import EXTRA, CrossingLabels
from .crossing_train import HOME as CROSSING_HOME
from .crossing_train import ROUNDS, driving_loss, require_same_drive, roster, used_seeds, verified
from .crossings import FAMILY, suite
from .memory_model import ARMS, fresh, is_memory_checkpoint, load, policy, save
from .recall import whole_drive
from .train import dump
from .versions import require_current

HOME = Path("experiments/run/memory")
PARENT = Path("experiments/run/crossing-models/c2.pt")
SEED = 902711
CHUNK, STREAMS = 64, 16
EPOCHS, RATES = (8, 6), (1.0e-4, 6.0e-5)  # first fit, then after a model has driven itself
SHARED = dict(hidden=180, crossing=0, other=0, share=0.3)  # drives made once, for every arm and seed
OWN = dict(hidden=72, crossing=24, other=5, share=0.0)  # drives each fitted model makes itself
KEYS = ("img_n", "img_u", "route", "bev_tok", "bev_msk", "curv", "acc", "sig", "stop", "yld", "w")


class RememberingTeacher(CrossingLabels):
    """`CrossingLabels` that keeps track of a walker who goes out of sight.

    Until the camera tracker has confirmed a walker, it knows no more than the car does. While that
    walker is then out of sight, it assumes they stand at the edge of the parked vehicle and may step
    out at any moment. It never learns that a hidden walker has started to move.
    """

    CREEP = 3.0  # m/s when passing someone who is out of sight

    def attach(self, world):
        self.world, self.known, self.last = world, False, None

    def step(self, obs):
        walker = self.world.custom_npcs[-1] if self.world.spec.walker_s is not None else None
        if walker is not None:
            x, y = (float(v) for v in walker["obj"].position)
            c, s = math.cos(obs["heading"]), math.sin(obs["heading"])
            dx, dy = x - obs["pos"][0], y - obs["pos"][1]
            here = (c * dx + s * dy, -s * dx + c * dy)
            before, self.last = self.last, (x, y)
            vx, vy = ((x - before[0]) * 20.0, (y - before[1]) * 20.0) if before else (0.0, 0.0)
            people = [t for t in obs["bev_tracks"] if t.tag == "person" and t.confirmed]
            in_sight = any(math.hypot(t.x - here[0], t.y - here[1]) < 3.5 for t in people)
            self.known |= in_sight
            if self.known and in_sight:
                true = EgoTrack(
                    -1, "person", *here, c * vx + s * vy, -s * vx + c * vy, math.hypot(*here), 0.0, 0.95, 20, 0, True, (),
                    sigma_m=0.3, age_s=0.0, visibility="observed",
                )
                obs = dict(obs, bev_tracks=[t for t in obs["bev_tracks"] if t.tag != "person"] + [true])
            elif self.known:
                ahead = self.world.spec.walker_s - obs["ego_s"]
                act = super().step(obs)
                if -0.5 < ahead < 40.0:
                    wanted = self.CREEP + 0.25 * max(0.0, ahead - 6.0)
                    limit = float(np.clip(1.1 * (wanted - obs["speed"]), -3.5, 2.0))
                    if limit < act.accel_mps2:
                        pedal = _accel_to_throttle_brake(limit, obs["speed"])
                        act = replace(act, accel_mps2=limit, throttle_brake=pedal, should_stop=limit < -1.0, debug={"reason": "bev_pedestrian"})
                return act
        return super().step(obs)


def drive(spec, detector, student, share):
    """One labeled drive, in order. The same fields as `adapt.episode`."""
    random.seed(spec.seed)
    np.random.seed(spec.seed)  # noqa: NPY002, the simulator reads the global generator
    torch.manual_seed(spec.seed)
    rng = np.random.default_rng(spec.seed)
    camera = evaluate.ImageTracks(detector, threshold=evaluate.RULES["threshold"])
    world = evaluate.ChallengeWorld(spec, rig=FixedRig(spec, perception=camera, size=tuple(evaluate.RULES["render"]), stride=4))
    world._collect_actors = world.bev.step = evaluate.forbidden
    teacher, road, data = RememberingTeacher(), RoadTracks(), defaultdict(list)
    try:
        obs = world.reset()
        teacher.reset(spec)
        teacher.attach(world)
        student.reset(None)
        done = False
        while not done:
            target = teacher.step(obs)
            choice = student.step(evaluate.policy_inputs(obs))
            near, upper = obs_to_img_tensors(obs)
            tracks, speed = road.step(obs)
            tokens, mask = encode_road(tracks, speed)
            reason = target.debug["reason"]
            person = reason == "bev_pedestrian" or any(t.tag == "person" and t.confirmed and -2 < t.x < 45 for t in tracks)
            yielding = reason.startswith("bev_")
            values = dict(
                img_n=near, img_u=upper, route=encode_route_vec(obs, stop_cleared=teacher._cleared_stop), bev_tok=tokens, bev_msk=mask,
                curv=target.curvature_left_rad_m, acc=target.accel_mps2, sig=LIGHT_TO_IDX[obs["traffic_light_state"]],
                stop=float(target.should_stop), yld=float(yielding), w=8.0 if person else 4.0 if yielding or target.should_stop else 1.0,
            )
            for key, value in values.items():
                data[key].append(value)
            act = target if rng.random() < share else choice
            student._prev_steer = act.steer_norm
            obs, done = world.step(act.steer_norm, act.throttle_brake)
        seen = getattr(world, "confirmed_before_hiding", 0)
        row = dict(steps=world.step_idx, arrived=world.arrived, errors=world.violations, seen_before_hiding=int(seen))
    finally:
        world.close()
    kinds = dict(img_n=np.uint8, img_u=np.uint8, bev_msk=bool, sig=np.int64)
    return {k: np.array(v, dtype=kinds.get(k, np.float32)) for k, v in data.items()}, row


def spec_from(row):
    return (hidden.HiddenSpec if "parked" in row else ChallengeSpec)(**row)


def scenes(stage):
    """Training worlds only. `own` is the same for every arm and seed, so only the driver differs."""
    plan = dict(shared=SHARED, own=OWN)[stage]
    used = used_seeds()
    for k in range(len(ROUNDS)):
        used |= {s.seed for s in roster(k)}
    if stage == "own":
        used |= {s.seed for s in scenes("shared")}
    offset = 0 if stage == "shared" else 1000
    result = [s for s in hidden.suite("train", SEED + offset, 2 * plan["hidden"]) if s.seed not in used][: plan["hidden"]]
    used |= {s.seed for s in result}
    result += [s for s in suite("train", SEED + offset + 1, 2 * plan["crossing"] + 1) if s.seed not in used][: plan["crossing"]]
    used |= {s.seed for s in result}
    if plan["other"]:
        groups = defaultdict(list)
        for s in sample_suite("train", SEED + offset + 2, 4 * plan["other"]):
            if s.family != FAMILY and s.seed not in used and len(groups[s.family]) < plan["other"]:
                groups[s.family].append(s)
        result += [s for group in groups.values() for s in group]
    require(len(result) == plan["hidden"] + plan["crossing"] + plan["other"] * (len(FAMILIES) - 1), "short roster")
    require(len({s.seed for s in result}) == len(result) and all(3000 <= s.seed < 10000 for s in result), "bad training seed")
    return result


def collect(folder, stage, student, jobs):
    from .simulate import prepare, speed_up
    from .workers import each

    folder.mkdir(parents=True, exist_ok=True)
    detector = prepare()
    hidden.install()
    driver = policy(student)
    if not is_memory_checkpoint(student):
        speed_up(driver)
    share, stamp = dict(shared=SHARED, own=OWN)[stage]["share"], checksum(student)
    rows = [asdict(s) for s in scenes(stage)]

    def work(number):
        spec = spec_from(rows[number])
        data, row = drive(spec, detector, driver, share)
        out = folder / f"scene_{number:03d}.npz"
        np.savez(out, **data)
        made = dict(simulator=VERSION, scenario_id=spec.scenario_id, seed=spec.seed, student=stamp, sha256=checksum(out))
        dump(out.with_suffix(".json"), dict(**row, **made))

    paths = [folder / f"scene_{n:03d}.npz" for n in range(len(rows))]
    require(set(folder.glob("scene_*.npz")) <= set(paths), f"{folder} holds drives that are not in the plan")
    tasks = []
    for n, path in enumerate(paths):
        if path.with_suffix(".json").exists():
            require_same_drive(path, rows[n], stamp)
        else:
            tasks.append((path.stem, n))
    failed = each(tasks, work, jobs, folder / "logs")
    require(not failed, "failed drives: " + ", ".join(failed))
    done = [json.loads(path.with_suffix(".json").read_text()) for path in paths]
    print("collected", len(done), "collisions", sum(d["errors"]["collision"] for d in done), flush=True)


def drives(folders):
    """Every drive in order, one dict of arrays per drive, and one digest of all their files."""
    for plan in (EXTRA / "scenes.json", *(CROSSING_HOME / f"round{k}/scenes.json" for k in range(len(ROUNDS)))):
        require_current(json.loads(plan.read_text()), str(plan))
    paths = [p for k in range(len(ROUNDS)) for p in sorted((CROSSING_HOME / f"round{k}").glob("scene_*.npz"))]
    require(len(paths) == sum(r[1] + sum(r[2].values()) for r in ROUNDS), "incomplete crossing drives")
    paths += [EXTRA / f"camera_{i:03d}.npz" for i in range(40)]
    for folder in folders:
        found = sorted(folder.glob("scene_*.npz"))
        require(found, f"no drives in {folder}")
        paths += found
    result, digest = [], hashlib.sha256()
    for path in paths:
        digest.update(verified(path).encode())
        with np.load(path, allow_pickle=False) as archive:
            result.append({k: torch.from_numpy(archive[k]) for k in KEYS})
    return result, digest.hexdigest()


def losses(out, b, valid):
    """The weighted mean loss over the valid ticks of a chunk."""
    weight = b["w"] * valid
    return (weight * driving_loss(out, b)).sum() / weight.sum().clamp(min=1.0)


def train(planner, data, real, *, epochs, lr, device, seed):
    """Whole drives in parallel streams, 64 ticks at a time, carrying state between chunks."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    planner.to(device).train()
    for module in planner.modules():
        if isinstance(module, torch.nn.BatchNorm2d):
            module.eval()  # neighboring frames are too alike to estimate statistics from
    added = [*planner.gru.parameters(), *planner.back.parameters()]
    groups = [dict(params=list(planner.base.parameters()), lr=lr), dict(params=added, lr=8 * lr)]
    opt = torch.optim.AdamW(groups, weight_decay=1e-2, fused=device.type == "cuda")
    batches = math.ceil(len(data) / STREAMS)
    steps_left = epochs * batches
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps_left)
    real = {k: torch.from_numpy(v).to(device) for k, v in real.items()}
    report = []
    for _ in range(epochs):
        order, total, count = rng.permutation(len(data)), 0.0, 0
        for start in range(0, len(order), STREAMS):
            group = [data[i] for i in order[start : start + STREAMS]]
            longest = max(len(d["acc"]) for d in group)
            jitter = 1.0 + (torch.rand(1, len(group), 1, 1, 1, device=device) - 0.5) * 0.22
            state = None
            for tick in range(0, longest, CHUNK):
                span = min(CHUNK, longest - tick)
                chunk, valid = {}, torch.zeros(span, len(group), device=device)
                for key in KEYS:
                    first = group[0][key]
                    block = torch.zeros(span, len(group), *first.shape[1:], dtype=first.dtype)
                    for j, d in enumerate(group):
                        part = d[key][tick : tick + span]
                        block[: len(part), j] = part
                        if key == "acc":
                            valid[: len(part), j] = 1.0
                    chunk[key] = block.to(device, non_blocking=True)
                near, upper = ((chunk[k].float() / 255.0 * jitter).clamp(0.0, 1.0).flatten(0, 1) for k in ("img_n", "img_u"))
                ones = torch.ones(len(near), device=device)
                z = planner.frames(near, upper, *(chunk[k].flatten(0, 1) for k in ("route", "bev_tok", "bev_msk")), ones)
                z, state = planner.recur(z.view(span, len(group), -1), state)
                state = state.detach()
                loss = losses(planner.heads(z), chunk, valid)
                pick = torch.from_numpy(rng.integers(0, len(real["y_stop"]), 16)).to(device)
                a = {k: v[pick] for k, v in real.items()}
                empty = torch.zeros(16, 12, chunk["bev_tok"].shape[-1], device=device)
                blank = torch.zeros(16, device=device)
                y = planner.frames(a["img_n"].float() / 255.0, a["img_u"].float() / 255.0, a["route"], empty, empty[..., 0] > 0, blank)
                out = planner.heads(planner.recur(y[None], None)[0][0])
                extra = F.binary_cross_entropy_with_logits(out["stop_logit"], a["y_stop"]) + 0.25 * F.smooth_l1_loss(out["decel_mps2"], a["y_dec"])
                opt.zero_grad()
                (loss + 0.12 * extra).backward()
                torch.nn.utils.clip_grad_norm_(planner.parameters(), 2.0)
                opt.step()
                total, count = total + loss.detach(), count + 1
            schedule.step()
        report.append(round(float(total) / count, 4))
    return report


def fit(arm, seed, parent, folders, out, epochs, lr):
    require(not out.exists(), "already fitted")
    start = time.monotonic()
    data, data_sha256 = drives(folders)
    planner = load(parent) if is_memory_checkpoint(parent) else fresh(arm, parent)
    require(planner.arm == arm, "parent belongs to another arm")
    if arm == "recall":
        for d in data:
            found = whole_drive(*(d[k].numpy() for k in ("bev_tok", "bev_msk", "route")))
            d["bev_tok"], d["bev_msk"] = map(torch.from_numpy, found)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("fitting", arm, seed, len(data), "drives", sum(len(d["acc"]) for d in data), "ticks", round(time.monotonic() - start), "s to load", flush=True)
    curve = train(planner, data, load_real_av2_cotrain(), epochs=epochs, lr=lr, device=device, seed=SEED + seed)
    require(np.isfinite(curve).all(), "nonfinite loss")
    out.parent.mkdir(parents=True, exist_ok=True)
    # The checkpoint appears last, so an existing one is always complete and has its record.
    partial = out.with_suffix(".partial")
    save(partial, planner, seed=seed, parent=checksum(parent))
    record = dict(
        arm=arm, seed=seed, sha256=checksum(partial), parent=checksum(parent), drives=len(data), data_sha256=data_sha256, epochs=epochs, lr=lr,
    )
    dump(out.with_suffix(".json"), dict(**record, loss=curve, seconds=round(time.monotonic() - start, 1)))
    partial.replace(out)
    print("fitted", out.name, curve, round(time.monotonic() - start, 1), "s", flush=True)


def step(name, *arguments):
    """Each stage gets its own process: a process that has used the GPU for training cannot safely fork simulators."""
    subprocess.run([sys.executable, "-m", "experiments.memory_train", name, *map(str, arguments)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for name, text in (("shared", "make the drives every arm and seed trains on"), ("own", "let one fitted model make its own drives")):
        part = sub.add_parser(name, help=text)
        part.add_argument("folder", type=Path)
        part.add_argument("student", type=Path)
        part.add_argument("--jobs", type=int, default=12)
    part = sub.add_parser("fit", help="fit one model")
    part.add_argument("arm", choices=ARMS)
    part.add_argument("seed", type=int)
    part.add_argument("parent", type=Path)
    part.add_argument("out", type=Path)
    part.add_argument("folders", type=Path, nargs="+")
    part.add_argument("--epochs", type=int, required=True)
    part.add_argument("--lr", type=float, required=True)
    part = sub.add_parser("run", help="fit, drive and fit again, for each arm and seed given")
    part.add_argument("--arm", choices=ARMS, action="append")
    part.add_argument("--seed", type=int, action="append", required=True)
    part.add_argument("--jobs", type=int, default=12)
    a = parser.parse_args()
    if a.action in ("shared", "own"):
        collect(a.folder, a.action, a.student, a.jobs)
    elif a.action == "fit":
        torch.set_num_threads(4)
        fit(a.arm, a.seed, a.parent, a.folders, a.out, a.epochs, a.lr)
    else:
        shared, models = HOME / "shared", HOME / "models"
        # All arms of a seed train on the same machine, so their shared drives are the same files.
        step("shared", shared, PARENT, "--jobs", a.jobs)
        for seed in a.seed:
            for arm in a.arm or ARMS:
                first, last, own = models / f"{arm}-{seed}-a.pt", models / f"{arm}-{seed}.pt", HOME / f"{arm}-{seed}"
                if not first.exists():
                    step("fit", arm, seed, PARENT, first, shared, "--epochs", EPOCHS[0], "--lr", RATES[0])
                step("own", own, first, "--jobs", a.jobs)
                if not last.exists():
                    step("fit", arm, seed, first, last, shared, own, "--epochs", EPOCHS[1], "--lr", RATES[1])


if __name__ == "__main__":
    main()
