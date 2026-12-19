"""Preregister, run and resume local paired camera experiments. No vehicle messaging or control."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
import random
import secrets
import time
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch
from openpilot.tools.e2e_sim import challenge
from openpilot.tools.e2e_sim.challenge import (
    FAMILIES,
    ChallengeSpec,
    ChallengeWorld,
    sample_suite,
)
from openpilot.tools.e2e_sim.runner import _write_mp4_h264
from openpilot.tools.e2e_sim.scenarios import (
    ScenarioSpec,
    UrbanWorldWrapper,
    build_eval25,
)
from openpilot.tools.e2e_sim.sensors import FixedRig
from openpilot.tools.surround_lab import depth
from openpilot.tools.surround_lab.detector import YOLOX_S_SHA256, Detector
from openpilot.tools.surround_lab.image_tracks import FORWARD, RING, ImageTracks
from openpilot.tools.surround_lab.rig import View, require

from e2e_planner.causal import checksum
from e2e_planner.train_dagger import E2ENeuralPolicy, E2EUrbanPlanner

from .evidence import make_frame
from .train import dump, load_policy

WEIGHTS = Path("view/detection/yolox_s.onnx")
LAYOUTS = {"sim": None, "seven": RING, "forward": FORWARD, "front": (View.FRONT,), "empty": ()}
KEYS = frozenset(
    {
        "rgb_wide",
        "upper_rgb",
        "pos",
        "heading",
        "speed",
        "ego_s",
        "geometry",
        "bev_tracks",
        "route_waypoints_ego",
        "desire_id",
        "stop_line_dist_m",
        "stop_required",
        "target_speed_mps",
    }
)
RULES = {
    "control_hz": 20,
    "detection_hz": 5,
    "render": [512, 256],
    "threshold": 0.28,
    "primary": "Arrive before the horizon without a registered collision, red crossing, missed stop or route departure. "
    "Challenge episodes also check the front bumper for red and ten consecutive ticks at <=0.6 m/s before the stop line.",
    "primary_pair": "seven minus sim on the same scenarios",
    "secondary_pairs": ["seven minus forward", "seven minus front"],
    "missing": "No silent skips. A missing or changed run blocks aggregation.",
    "interval": "10000 stratified paired case bootstrap draws, by family",
    "navigation": "All arms receive route, odometry, fixed speed targets, required stops and stop-line geometry.",
    "traffic": "All arms infer signal color from forward RGB. Actor positions are prohibited on camera arms.",
    "task": "Randomized instances within known families, image-space exposure, haze and rain. No tire-grip change.",
    "action": "Neural output with steering slew and the common simulation adapter. No oracle or actuator governor.",
    "score_scope": "Synthetic research only. No road or hardware claim.",
}


def version():
    sim = Path(challenge.__file__).parent
    surround = Path(depth.__file__).parent
    files = [sim / file for file in ("route.py", "policies.py", "sensors.py", "scenarios.py", "challenge.py", "camera_rig.py")]
    files.extend(surround / file for file in ("depth.py", "image_tracks.py", "bev.py", "rig.py", "detector.py"))
    files.extend(Path("e2e_planner") / file for file in ("model.py", "train_dagger.py", "causal.py"))
    files.extend([Path(__file__), Path(__file__).with_name("train.py")])
    return {f.parent.name + "/" + f.name: checksum(f) for f in files}


def register(folder, checkpoint, split="test", *, per_family=20, seed=None, arms=("sim", "seven", "forward", "front")):
    require(split in ("test", "dev", "legacy"), "invalid split")
    require(arms and len(set(arms)) == len(arms) and set(arms) <= set(LAYOUTS), "invalid arms")
    require(checksum(WEIGHTS) == YOLOX_S_SHA256, "unrecognized weights")
    if split == "test":
        require(set(arms) == {"sim", "seven", "forward", "front"} and per_family >= 20, "incomplete test design")
    if seed is None:
        seed = secrets.randbits(50) if split == "test" else 1337
    scenes = build_eval25() if split == "legacy" else sample_suite(split, seed, per_family)
    require(len({s.seed for s in scenes}) == len(scenes), "reused world seed")
    if split == "test":
        require(all(s.seed >= 20000 for s in scenes), "training or development seed")
    data = dict(
        schema=1,
        registered_utc=datetime.now(timezone.utc).isoformat(),
        split=split,
        seed=seed,
        arms=list(arms),
        rules=RULES,
        model=checkpoint.name,
        checkpoint_sha256=checksum(checkpoint),
        detector_sha256=YOLOX_S_SHA256,
        source=version(),
        scenes=[asdict(s) for s in scenes],
    )
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / "design.json"
    with path.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
    print("registered", split, checksum(path), len(scenes), "scenarios", len(scenes) * len(arms), "episodes", flush=True)


def read_design(folder, checkpoint):
    path = folder / "design.json"
    data = json.loads(path.read_text())
    require(checksum(checkpoint) == data["checkpoint_sha256"] and checksum(WEIGHTS) == data["detector_sha256"], "model changed")
    require(version() == data["source"] and data["rules"] == RULES, "registered policy, scoring or simulation code changed")
    kind = ScenarioSpec if data["split"] == "legacy" else ChallengeSpec
    scenes = [kind(**s) for s in data["scenes"]]
    require(len({s.scenario_id for s in scenes}) == len(scenes), "repeated scenario")
    if data["split"] == "test":
        expected = sample_suite("test", data["seed"], len(scenes) // len(FAMILIES))
        require(scenes == expected, "test roster changed")
    return data, scenes, checksum(path)


def forbidden():
    raise AssertionError("camera policy attempted to access simulator actor table")


def policy_inputs(obs):
    return {k: obs[k] for k in KEYS}


def stats(times):
    return (
        None
        if not times
        else {
            k: round(float(v), 3)
            for k, v in zip(("mean", "p50", "p95"), (np.mean(times), *np.quantile(times, [0.5, 0.95])), strict=True)
        }
    )


def digest(arr):
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def run_case(policy, spec, arm, detector, video=None):
    t0 = time.perf_counter()
    random.seed(spec.seed)
    np.random.seed(spec.seed)
    torch.manual_seed(spec.seed)
    tracker = ImageTracks(detector, roles=LAYOUTS[arm], threshold=RULES["threshold"]) if LAYOUTS[arm] else None
    rig = FixedRig(spec, perception=tracker, size=tuple(RULES["render"]), stride=RULES["control_hz"] // RULES["detection_hz"])
    challenge_mode = isinstance(spec, ChallengeSpec)
    world = (ChallengeWorld if challenge_mode else UrbanWorldWrapper)(spec, rig=rig, single_cam=True)
    if arm != "sim":
        world._collect_actors = forbidden
        world.bev.step = forbidden
        if arm == "empty":
            rig.perception = type("Empty", (), {"reset": lambda *_: None, "step": lambda *_: ([], [])})()
    frames = []
    times = []
    lateral = []
    min_gap = None
    trace = []
    distributions = Counter()
    steering = []
    first_brake = None
    try:
        obs = world.reset()
        policy.reset(None)
        require(int(world.env.current_seed) == spec.seed, "world seed mismatch")
        scene_hash = digest(np.round(world.route, 5))
        initial = digest(np.concatenate([rig.rgb[r] for r in RING]))
        # Subpixel OpenGL dithering can change exact RGB hashes on the same map.
        # Also retain downsampled luminance to audit visual pairing independently.
        small = np.stack(
            [cv2.resize(cv2.cvtColor(rig.rgb[r], cv2.COLOR_RGB2GRAY), (32, 16), interpolation=cv2.INTER_AREA) for r in RING]
        )
        preview = base64.b64encode(small.tobytes()).decode("ascii")
        start_xy = list(obs["pos"])
        done = False
        while not done:
            inp = policy_inputs(obs)
            tic = time.perf_counter()
            action = policy.step(inp)
            times.append((time.perf_counter() - tic) * 1.0e3)
            require(
                all(
                    math.isfinite(z)
                    for z in (action.steer_norm, action.throttle_brake, action.accel_mps2, action.curvature_left_rad_m)
                ),
                "nonfinite output",
            )
            lateral.append(obs["speed"] ** 2 * action.curvature_left_rad_m)
            steering.append(action.steer_norm)
            if first_brake is None and action.accel_mps2 < -1.0:
                first_brake = obs["step"]
            if obs["step"] % rig.stride == 0:
                if video is not None:
                    frames.append(make_frame(rig, obs, action, spec))
                confirmed = [t for t in obs["bev_tracks"] if t.confirmed]
                distributions.update(t.visibility for t in confirmed)
                road, _ = obs["geometry"].relative(confirmed, obs["pos"], obs["heading"], obs["speed"], near=obs["ego_s"])
                leads = [t.x for t in road if abs(t.y) <= 1.8 and t.x > 0.5]
                if leads:
                    min_gap = min(leads + ([min_gap] if min_gap is not None else []))
                trace.append(
                    [
                        obs["step"],
                        round(obs["speed"], 3),
                        round(obs["ego_s"], 3),
                        round(obs["lat_err_m"], 3),
                        round(action.accel_mps2, 3),
                        round(action.steer_norm, 4),
                        len(confirmed),
                        round(min(leads), 3) if leads else None,
                        obs["traffic_light_state"],
                        action.debug["reason"],
                    ]
                )
            obs, done = world.step(action.steer_norm, action.throttle_brake)
        violations = dict(world.violations)
        legacy_pass = bool(world.arrived and not any(violations.values()))
        checks = {}
        if challenge_mode:
            checks = dict(
                front_bumper_red=bool(world.crossed_on_red),
                stop_dwell_missed=bool(world.missed_hold),
                max_hold_ticks=int(world.longest_hold),
                pedestrian_clearance_m=world.min_pedestrian_m,
            )
            violations["red_light_run"] = bool(violations["red_light_run"] or world.crossed_on_red)
            violations["stop_sign_miss"] = bool(violations["stop_sign_miss"] or world.missed_hold)
        exhausted = not (world.arrived or violations["collision"] or violations["off_road"])
        full_pass = bool(world.arrived and not any(violations.values()))
        completion = round(float(np.clip(100.0 * world.prev_s / world.goal_s, 0, 100)), 3)
        require(rig.exposures == 1 + world.step_idx // rig.stride, "missed camera exposure")
        if tracker is not None:
            require(rig.exposures == tracker.frames, "skipped detector frame")
        require(
            all(n == (world.step_idx + 1 if r == View.FRONT else rig.exposures) for r, n in rig.captures.items()),
            "incomplete camera group",
        )
        result = dict(
            arm=arm,
            scenario_id=spec.scenario_id,
            family=spec.family,
            seed=spec.seed,
            policy=policy.name,
            weather=getattr(spec, "weather", "clear"),
            start_xy=start_xy,
            route_sha256=scene_hash,
            initial_rgb_sha256=initial,
            luma_b64=preview,
            goal_m=round(world.goal_s, 3),
            steps=world.step_idx,
            arrived=bool(world.arrived),
            full_pass=full_pass,
            legacy_pass=legacy_pass,
            **violations,
            timeout=exhausted,
            checks=checks,
            route_completion_pct=completion,
            first_brake_tick=first_brake,
            estimated_lead_min_m=round(min_gap, 2) if min_gap else None,
            mean_abs_steering=round(float(np.mean(np.abs(steering))), 4),
            lateral_jerk_proxy=round(float(np.mean((np.diff(lateral) * 20) ** 2) ** 0.5), 2) if len(lateral) > 1 else None,
            policy_ms=stats(times),
            perception_ms=stats(tracker.times) if tracker else None,
            exposures=rig.exposures,
            captures={v.name: n for v, n in rig.captures.items()},
            detections=tracker.detections if tracker else {},
            state_counts=dict(distributions),
            wall_s=round(time.perf_counter() - t0, 2),
        )
    finally:
        world.close()
    if video is not None:
        _write_mp4_h264(frames, video, fps=5)
        result["video"] = video.name
        result["video_sha256"] = checksum(video)
    return result, trace


def run(folder, checkpoint, *, only=(), arms=(), record=False):
    require(os.getenv("PYTHONHASHSEED") == "0", "use PYTHONHASHSEED=0 for these runs")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    data, scenes, design_hash = read_design(folder, checkpoint)
    require(set(only) <= {s.scenario_id for s in scenes} and set(arms) <= set(data["arms"]), "unknown selection")
    if checkpoint.name.startswith("ckpt_dagger"):
        model = E2EUrbanPlanner()
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["state_dict"])
        policy = E2ENeuralPolicy(model, name=checkpoint.stem, geometry="route")
    else:
        policy = load_policy(checkpoint)
    detector = Detector(WEIGHTS, 3)
    for idx, spec in enumerate(scenes):
        if only and spec.scenario_id not in only:
            continue
        for arm in data["arms"][idx % len(data["arms"]) :] + data["arms"][: idx % len(data["arms"])]:
            if arms and arm not in arms:
                continue
            name = f"{spec.scenario_id}_{arm}"
            out = folder / "episodes" / f"{name}.json"
            trace = folder / "traces" / f"{name}.json"
            if out.exists():
                old = json.loads(out.read_text())
                require(old["design"] == design_hash and old["trace_sha256"] == checksum(trace), "previous result changed")
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            trace.parent.mkdir(parents=True, exist_ok=True)
            video = folder / "media" / f"{name}.mp4" if arm == "seven" and record and idx < len(FAMILIES) else None
            print("start", name, flush=True)
            row, history = run_case(policy, spec, arm, detector, video)
            dump(
                trace,
                dict(
                    columns=[
                        "tick",
                        "speed_mps",
                        "progress_m",
                        "route_error_m",
                        "model_accel",
                        "steering",
                        "tracks",
                        "lead_arc_m",
                        "signal_truth",
                        "decision",
                    ],
                    samples=history,
                ),
            )
            dump(out, dict(design=design_hash, trace_sha256=checksum(trace), **row))
            print(
                "done",
                name,
                "PASS"
                if row["full_pass"]
                else [k for k in ("collision", "off_road", "stop_sign_miss", "red_light_run", "timeout") if row[k]],
                row["steps"],
                row["route_completion_pct"],
                row["wall_s"],
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("register", "run"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--split", choices=("legacy", "test", "dev"), default="dev")
    parser.add_argument("--size", type=int, default=20)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--arm", choices=LAYOUTS, action="append")
    parser.add_argument("--case", action="append")
    parser.add_argument("--record", action="store_true")
    a = parser.parse_args()
    if a.action == "register":
        register(
            a.folder, a.checkpoint, a.split, per_family=a.size, seed=a.seed, arms=a.arm or ["sim", "seven", "forward", "front"]
        )
    else:
        run(a.folder, a.checkpoint, only=a.case or (), arms=a.arm or (), record=a.record)


if __name__ == "__main__":
    main()
