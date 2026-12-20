"""Exploratory replay of an unmodified checkpoint. Annotations are added after each prediction."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from openpilot.tools.e2e_sim.challenge import (
    ChallengeWorld,
    pedestrian_clearance,
    sample_suite,
)
from openpilot.tools.e2e_sim.route import route_tracks
from openpilot.tools.e2e_sim.sensors import FixedRig
from openpilot.tools.surround_lab.image_tracks import Detector, ImageTracks

from .evaluate import RULES, WEIGHTS, forbidden, policy_inputs
from .evidence import make_frame
from .screen import PER_FAMILY, SEED
from .train import dump, load_policy


def diagnostic(ckpt, case, folder, *, spec=None):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    locked = {s.scenario_id: s for s in sample_suite("dev", SEED, PER_FAMILY)}
    sp = locked[case] if spec is None else spec
    if sp.scenario_id != case:
        raise ValueError("scenario identity mismatch")
    random.seed(sp.seed)
    np.random.seed(sp.seed)
    torch.manual_seed(sp.seed)
    policy = load_policy(ckpt)
    camera = ImageTracks(Detector(WEIGHTS, 3), threshold=RULES["threshold"])
    rig = FixedRig(sp, perception=camera, size=tuple(RULES["render"]), stride=4)
    world = ChallengeWorld(sp, single_cam=True, rig=rig)
    world._collect_actors = forbidden
    world.bev.step = forbidden
    rows = []
    folder.mkdir(exist_ok=True, parents=True)
    try:
        obs = world.reset()
        policy.reset(None)
        done = False
        while not done:
            act = policy.step(policy_inputs(obs))
            if obs["step"] % 4 == 0:
                image = make_frame(rig, obs, act, sp)
                cv2.imwrite(str(folder / f"{obs['step']:04d}.jpg"), image)
                projected, _ = route_tracks(obs)
                tracks = [
                    dict(
                        id=t.track_id,
                        tag=t.tag,
                        along=t.x,
                        left=t.y,
                        speed=t.vx,
                        lateral_speed=t.vy,
                        uncertainty=t.sigma_m,
                        status=t.visibility,
                        age=t.age_s,
                        confirmed=t.confirmed,
                        hits=t.hits,
                    )
                    for t in projected
                ]
                # Score-only ground truth. These values are not returned to the policy.
                labels = []
                host = world.geometry.project(obs["pos"], near=obs["ego_s"])
                for npc in world.custom_npcs:
                    pp = npc["obj"].position
                    loc = world.geometry.project(pp, near=obs["ego_s"], span=90.0)
                    labels.append(dict(kind=npc["kind"], along=loc.s - host.s, left=loc.offset))
                    if npc["kind"] == "pedestrian":
                        ego = world.env.agent
                        labels[-1]["clearance"] = pedestrian_clearance(
                            obs["pos"], obs["heading"], ego.LENGTH, ego.WIDTH, pp, npc["obj"].RADIUS
                        )
                rows.append(
                    dict(
                        step=obs["step"],
                        t=obs["t_s"],
                        speed=obs["speed"],
                        accel=act.accel_mps2,
                        state=act.debug,
                        tracks=tracks,
                        score_only=labels,
                    )
                )
            obs, done = world.step(act.steer_norm, act.throttle_brake)
        result = dict(
            case=case,
            checkpoint=ckpt.name,
            violations=world.violations,
            arrived=world.arrived,
            steps=world.step_idx,
            clearance=world.min_pedestrian_m,
            rows=rows,
        )
        dump(folder / "trace.json", result)
        print(case, world.violations, world.step_idx)
    finally:
        world.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("case")
    parser.add_argument("out", type=Path)
    opts = parser.parse_args()
    diagnostic(opts.model, opts.case, opts.out)
