"""Register, run and resume paired comparisons of camera layouts on development worlds. No vehicle messaging or control.

The locked test is in `benchmark.py`. It drives through the same `run_case`.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
import random
import time
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch
from openpilot.tools.e2e_sim import VERSION
from openpilot.tools.e2e_sim.challenge import FAMILIES, ChallengeSpec, ChallengeWorld, sample_suite
from openpilot.tools.e2e_sim.openpilot_view import OpenpilotRig
from openpilot.tools.e2e_sim.runner import _write_mp4_h264
from openpilot.tools.e2e_sim.sensors import FixedRig
from openpilot.tools.surround_lab.detector import YOLOX_S_SHA256, Detector
from openpilot.tools.surround_lab.image_tracks import FORWARD, RING, ImageTracks
from openpilot.tools.surround_lab.rig import View, require

from e2e_planner.causal import checksum

from .evidence import make_frame
from .train import dump, load_policy
from .versions import check_source, digests, require_current

WEIGHTS = Path("view/detection/yolox_s.onnx")
LAYOUTS = {"sim": None, "seven": RING, "forward": FORWARD, "front": (View.FRONT,)}  # cameras that look for objects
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
OPENPILOT_KEYS = frozenset({"pair_yuv6", "speed", "desire_id", "target_speed_mps"})
RULES = {
    "control_hz": 20,
    "detection_hz": 5,
    "render": [512, 256],
    "threshold": 0.28,
    "primary": "Arrive in time without a collision, a red crossing, a missed stop or leaving the route. The front bumper decides at the line. "
    "It must not cross while the light is red. A stop needs ten ticks in a row at 0.6 m/s or less with the bumper in the last 9.5 m before the line.",
    "missing": "No silent skips. A missing or changed run blocks aggregation.",
    "interval": "10000 stratified paired case bootstrap draws, by family",
    "navigation": "The neural planners receive route, odometry, fixed speed targets, required stops and stop-line geometry. "
    "Stock openpilot receives its two camera views, the speed of the car, a set cruise speed and a turn request.",
    "traffic": "Every arm sees the color of the light only in the image. Actor positions are prohibited on camera arms.",
    "task": "Randomized instances within known families, image-space exposure, haze and rain. No tire-grip change.",
    "action": "Neural output with steering slew and the common simulation adapter, which brakes harder than real tires can. "
    "Requests of stock openpilot are carried out exactly. No oracle or actuator governor.",
    "score_scope": "Synthetic research only. No road or hardware claim.",
}
TRACE_EVERY = RULES["control_hz"] // RULES["detection_hz"]  # ticks
SOURCES = (
    *(f"e2e_sim/{name}.py" for name in ("route", "policies", "sensors", "scenarios", "challenge", "camera_rig", "openpilot_view")),
    *(f"surround_lab/{name}.py" for name in ("depth", "image_tracks", "bev", "rig", "detector")),
    *(f"e2e_planner/{name}.py" for name in ("model", "train_dagger", "causal")),
    "experiments/evaluate.py",
    "experiments/train.py",
)


def register(folder, checkpoint, *, per_family=20, seed=1337, arms=tuple(LAYOUTS)):
    require(arms and len(set(arms)) == len(arms) and set(arms) <= set(LAYOUTS), "invalid arms")
    require(checksum(WEIGHTS) == YOLOX_S_SHA256, "unrecognized weights")
    scenes = sample_suite("dev", seed, per_family)
    data = dict(
        schema=1,
        simulator=VERSION,
        registered_utc=datetime.now(timezone.utc).isoformat(),
        split="dev",
        seed=seed,
        arms=list(arms),
        rules=RULES,
        model=checkpoint.name,
        checkpoint_sha256=checksum(checkpoint),
        detector_sha256=YOLOX_S_SHA256,
        source=digests(SOURCES),
        scenes=[asdict(s) for s in scenes],
    )
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / "design.json"
    with path.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
    print("registered", checksum(path), len(scenes), "scenarios", len(scenes) * len(arms), "episodes", flush=True)


def read_design(folder, checkpoint):
    """A design that may be run or resumed here."""
    path = folder / "design.json"
    data = json.loads(path.read_text())
    require_current(data, str(path))
    check_source(data)
    require(data["rules"] == RULES, "registered scoring rules changed")
    require(checksum(checkpoint) == data["checkpoint_sha256"] and checksum(WEIGHTS) == data["detector_sha256"], "model changed")
    scenes = [ChallengeSpec(**s) for s in data["scenes"]]
    require(len({s.scenario_id for s in scenes}) == len(scenes), "repeated scenario")
    return data, scenes, checksum(path)


def forbidden():
    raise AssertionError("camera policy attempted to access simulator actor table")


class NoTracks:
    """Perception for a driver that does its own."""

    def reset(self, cameras):
        pass

    def step(self, *_):
        return [], []


def policy_inputs(obs, keys=KEYS):
    return {k: obs[k] for k in keys}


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
    """One drive and its trace. `arm` is a camera layout for a neural planner, or `openpilot` for the stock model with its own camera."""
    t0 = time.perf_counter()
    random.seed(spec.seed)
    np.random.seed(spec.seed)
    torch.manual_seed(spec.seed)
    tracker, keys = None, KEYS
    if arm == "openpilot":
        rig, keys = OpenpilotRig(spec), OPENPILOT_KEYS
        rig.perception = NoTracks()
    else:
        if LAYOUTS[arm]:
            tracker = ImageTracks(detector, roles=LAYOUTS[arm], threshold=RULES["threshold"])
        rig = FixedRig(spec, perception=tracker, size=tuple(RULES["render"]), stride=TRACE_EVERY)
    world = ChallengeWorld(spec, rig=rig)
    if arm != "sim":
        world._collect_actors = world.bev.step = forbidden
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
        initial = digest(np.concatenate([rig.rgb[r] for r in rig.roles]))
        # Subpixel OpenGL dithering can change exact RGB hashes on the same map.
        # Also retain downsampled luminance to audit visual pairing independently.
        small = np.stack(
            [cv2.resize(cv2.cvtColor(rig.rgb[r], cv2.COLOR_RGB2GRAY), (32, 16), interpolation=cv2.INTER_AREA) for r in rig.roles]
        )
        preview = base64.b64encode(small.tobytes()).decode("ascii")
        start_xy = list(obs["pos"])
        done = False
        while not done:
            inp = policy_inputs(obs, keys)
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
            if obs["step"] % TRACE_EVERY == 0:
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
            weather=spec.weather,
            start_xy=start_xy,
            route_sha256=scene_hash,
            initial_rgb_sha256=initial,
            luma_b64=preview,
            goal_m=round(world.goal_s, 3),
            steps=world.step_idx,
            arrived=bool(world.arrived),
            full_pass=full_pass,
            **violations,
            timeout=exhausted,
            checks=world.checks(),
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
    parser.add_argument("--size", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--arm", choices=LAYOUTS, action="append")
    parser.add_argument("--case", action="append")
    parser.add_argument("--record", action="store_true")
    a = parser.parse_args()
    if a.action == "register":
        register(a.folder, a.checkpoint, per_family=a.size, seed=a.seed, arms=a.arm or tuple(LAYOUTS))
    else:
        run(a.folder, a.checkpoint, only=a.case or (), arms=a.arm or (), record=a.record)


if __name__ == "__main__":
    main()
