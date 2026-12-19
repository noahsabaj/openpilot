"""Optional, separately screened camera-domain student. New train seeds only.

Crossing supervision is used to generate training labels. It is never called by
the evaluation harness. Development and test policies are the same pure network.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import random
import time

import cv2
import numpy as np
import torch
from openpilot.tools.e2e_sim.challenge import FAMILIES, ChallengeWorld, sample_suite
from openpilot.tools.e2e_sim.policies import OracleExpertPolicy, _accel_to_throttle_brake, encode_route_vec
from openpilot.tools.e2e_sim.route import ROAD_DIM, RoadTracks, encode_road
from openpilot.tools.e2e_sim.sensors import FixedRig
from openpilot.tools.surround_lab.image_tracks import ImageTracks, Detector
from openpilot.tools.surround_lab.rig import require
from e2e_planner.train_dagger import LIGHT_TO_IDX, obs_to_img_tensors, train_round, load_real_av2_cotrain, merge_buffers
from e2e_planner.causal import checksum
from .evaluate import forbidden, policy_inputs, WEIGHTS, RULES
from .train import STORE, load_policy, dump
from .screen import HOME

EXTRA = Path("experiments/run/camera-training")
SEED = 471925
N = 40


def schedule():
    used = {r["seed"] for r in json.loads((STORE / "train.json").read_text())["scenes"]}
    need = dict(zip(FAMILIES, [2, 3, 2, 1, 4, 24, 4], strict=True))
    results = []
    counts = Counter()
    for spec in sample_suite("train", SEED, 80):
        if spec.seed in used or counts[spec.family] >= need[spec.family]:
            continue
        if spec.walker_s is not None:
            # Include people waiting on the shoulder as counterexamples along with
            # early, late and interrupted crossings from either side.
            i = counts[spec.family]
            if i % 6 == 0:
                spec = replace(spec, walker_start=45.0)
            elif i % 6 in (1, 4):
                spec = replace(spec, walker_start=round(spec.walker_start + 1.15, 3))
            elif i % 6 == 2:
                spec = replace(spec, walker_pause=1.15)
        counts[spec.family] += 1
        results.append(spec)
        if len(results) == N:
            break
    require(
        len(results) == N and len({s.seed for s in results}) == N and not {s.seed for s in results} & used, "invalid train roster"
    )
    return results


class CrossingLabels(OracleExpertPolicy):
    """Simulation-only teaching signal with an early slowdown around uncertain pedestrians."""

    def __init__(self):
        super().__init__(route_relative=True)
        self.kinematics = RoadTracks()
        self.approaching = {}

    def step(self, obs):
        act = super().step(obs)
        tracks, v = self.kinematics.step(obs)
        limit = act.accel_mps2
        for tr in tracks:
            if tr.tag != "person" or not tr.confirmed or not -0.3 < tr.x < 43.0 or abs(tr.y) > 8.0:
                continue
            distance = abs(tr.y)
            closing = -math.copysign(1.0, tr.y) * tr.vy
            lateral_uncertainty = min(0.9, 0.3 * (tr.sigma_m or 0.0))
            entering = closing > 0.28 and distance < 7.0 + lateral_uncertainty
            if entering:
                self.approaching[tr.track_id] = obs["step"]
            recent = obs["step"] - self.approaching.get(tr.track_id, -999) < 12
            # Relax once the person has crossed, is moving away and has cleared the lane.
            clearing = closing < -0.42 and distance > 1.65 + lateral_uncertainty
            if clearing:
                continue
            if entering or recent or distance <= 2.0 + lateral_uncertainty:
                stop_at = 6.4 + min(2.0, tr.sigma_m or 0.0)
                target = math.sqrt(2.0 * 1.95 * max(0.0, tr.x - stop_at))
                desired = -3.4 if tr.x <= stop_at + 0.3 else 1.3 * (target - v)
            else:
                # Waiting near the route is a reason to moderate the approach, not to stop indefinitely.
                target = 4.8 + max(0.0, tr.x - 7.0) * 0.235
                desired = 1.03 * (target - v)
            limit = min(limit, float(np.clip(desired, -3.5, 2.0)))
        if limit < act.accel_mps2:
            return replace(
                act,
                accel_mps2=limit,
                throttle_brake=_accel_to_throttle_brake(limit, obs["speed"]),
                should_stop=limit < -1.0,
                debug={"reason": "bev_pedestrian"},
            )
        return act


def episode(s, detector, student, beta):
    random.seed(s.seed)
    np.random.seed(s.seed)
    torch.manual_seed(s.seed)
    rng = np.random.default_rng(s.seed)
    cam = ImageTracks(detector, threshold=RULES["threshold"])
    rig = FixedRig(s, perception=cam, size=tuple(RULES["render"]), stride=4)
    world = ChallengeWorld(s, single_cam=True, rig=rig)
    world._collect_actors = forbidden
    world.bev.step = forbidden
    teacher = CrossingLabels()
    road = RoadTracks()
    data = defaultdict(list)
    try:
        obs = world.reset()
        teacher.reset(s)
        student.reset(None)
        done = False
        while not done:
            target = teacher.step(obs)
            prediction = student.step(policy_inputs(obs))
            f, u = obs_to_img_tensors(obs)
            tracks, v = road.step(obs)
            bt, bm = encode_road(tracks, v)
            person = any(t.tag == "person" and t.confirmed and -2 < t.x < 45 for t in tracks)
            yielding = target.debug["reason"].startswith("bev_")
            weight = 8.0 if person else (4.0 if yielding or target.should_stop else 1.0)
            values = dict(
                img_n=f,
                img_u=u,
                route=encode_route_vec(obs, stop_cleared=teacher._cleared_stop),
                bev_tok=bt,
                bev_msk=bm,
                curv=target.curvature_left_rad_m,
                acc=target.accel_mps2,
                sig=LIGHT_TO_IDX[obs["traffic_light_state"]],
                stop=float(target.should_stop),
                yld=float(yielding),
                w=weight,
            )
            for k, item in values.items():
                data[k].append(item)
            act = target if rng.random() < beta else prediction
            student._prev_steer = act.steer_norm
            obs, done = world.step(act.steer_norm, act.throttle_brake)
        summary = dict(steps=world.step_idx, beta=beta, arrived=world.arrived, errors=world.violations, detected=cam.detections)
    finally:
        world.close()
    dtypes = dict(img_n=np.uint8, img_u=np.uint8, bev_msk=bool, sig=np.int64)
    return {k: np.array(v, dtype=dtypes.get(k, np.float32)) for k, v in data.items()}, summary


def collect():
    start = time.monotonic()
    EXTRA.mkdir(parents=True, exist_ok=True)
    scenes = schedule()
    weights = STORE / "road_r0.pt"
    manifest = dict(
        collection_student=checksum(weights),
        model_sha256=checksum(WEIGHTS),
        seeds=[asdict(s) for s in scenes],
        source=checksum(Path(__file__)),
    )
    lock = EXTRA / "scenes.json"
    if lock.exists():
        require(manifest == json.loads(lock.read_text()), "collection inputs changed")
    else:
        dump(lock, manifest)
    detector = Detector(WEIGHTS, 2)
    student = load_policy(weights)
    for i, s in enumerate(scenes):
        path = EXTRA / f"camera_{i:03d}.npz"
        record = path.with_suffix(".json")
        if record.exists():
            require(checksum(path) == json.loads(record.read_text())["sha256"], "record changed")
            continue
        buf, row = episode(s, detector, student, 1.0 if i < 20 else 0.35)
        np.savez_compressed(path, **buf)
        dump(record, dict(**row, seed=s.seed, sha256=checksum(path)))
        print("collected", i, s.family, s.seed, row["steps"], row["errors"], round(time.monotonic() - start, 1), flush=True)


def fit():
    # Additional tuning never changes the selected base checkpoint.
    chosen = json.loads((HOME / "selection.json").read_text())["selected"]
    parent = STORE / chosen["checkpoint"]
    require(checksum(parent) == chosen["sha256"], "base checkpoint changed")
    out = EXTRA / "camera_adapted.pt"
    require(not out.exists(), "already fitted")
    student = load_policy(parent)
    real = load_real_av2_cotrain()
    rng = np.random.default_rng(SEED)
    buffers = []
    fingerprints = []
    for name, paths in [("camera", [EXTRA / f"camera_{i:03d}.npz" for i in range(N)]), ("road", sorted(STORE.glob("scene_*.npz")))]:
        for path in paths:
            fingerprints.append(checksum(path))
            with np.load(path, allow_pickle=False) as a:
                d = dict(a)
                if name == "road":
                    ix = rng.choice(len(d["acc"]), min(150, len(d["acc"])), replace=False)
                    d = {k: v[ix] for k, v in d.items()}
                buffers.append(d)
    merged = merge_buffers(buffers)
    torch.manual_seed(SEED)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print("fitting", len(merged["acc"]), device, flush=True)
    losses = train_round(student.model, merged, real, epochs=12, lr=1.1e-4, device=device, seed=SEED)
    require(np.isfinite(list(losses.values())).all(), "nonfinite loss")
    torch.save(
        dict(
            state_dict={k: v.detach().cpu().clone() for k, v in student.model.state_dict().items()},
            input_dim=ROAD_DIM,
            round="camera",
            samples=len(merged["acc"]),
            parent=chosen["sha256"],
        ),
        out,
    )
    dump(
        out.with_suffix(".json"),
        dict(sha256=checksum(out), parent=chosen["sha256"], frames=len(merged["acc"]), buffers=fingerprints, losses=losses),
    )
    print("fitted", losses, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["collect", "fit"])
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    collect() if args.action == "collect" else fit()
