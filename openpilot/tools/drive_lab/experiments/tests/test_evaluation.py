"""Guards on the paired protocol. No OpenGL driver needed."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from openpilot.tools.e2e_sim import VERSION
from openpilot.tools.e2e_sim.route import ROAD_DIM, Route

from e2e_planner.model import E2EUrbanPlanner
from e2e_planner.train_dagger import E2ENeuralPolicy, collect_dagger_rollouts, from_route_points
from experiments.adapt import schedule
from experiments.aggregate import aggregate, comparison, group_of
from experiments.evaluate import KEYS, OPENPILOT_KEYS, forbidden, policy_inputs, read_design, register
from experiments.train import STORE, load_policy


class ProtocolChecks(unittest.TestCase):
    def test_paired_bootstrap_and_ties(self):
        base = [
            dict(
                seed=i,
                scenario_id=str(i),
                family="a" if i < 2 else "b",
                start_xy=[0.0, 0.0],
                route_sha256="abc",
                goal_m=10.0,
                weather="clear",
                full_pass=False,
                collision=True,
            )
            for i in range(4)
        ]
        improved = [dict(row, full_pass=True, collision=False) for row in base]
        result = comparison(improved, base)
        self.assertEqual(result["delta_pp"], 100.0)
        self.assertEqual(result["paired_95pp"], [100.0, 100.0])
        self.assertEqual(result["collision_delta"], -4)
        self.assertEqual(comparison(base, base)["paired_95pp"], [0.0, 0.0])
        with self.assertRaises(ValueError):
            comparison(base, base[::-1])
        with self.assertRaises(ValueError):
            comparison(improved, base[:-1])
        self.assertEqual(comparison(improved, base, "collision")["delta_pp"], -100.0)

    def test_scenes_are_grouped_by_what_they_test(self):
        for name, group in (("test-pause-000", "pause"), ("test-5-000", "family"), ("B00-3", "family"), ("H00", "family")):
            self.assertEqual(group_of(dict(scenario_id=name, family="family")), group)

    def test_a_network_gets_the_distances_it_learned_from(self):
        road = np.stack([np.arange(0.0, 100.5, 0.5), np.zeros(201)], axis=1)
        obs = dict(geometry=Route(road), ego_s=40.7, stop_line_dist_m=9.6, pos=(40.7, 0.0), heading=0.0)
        rounded = from_route_points(obs, 1.9)
        self.assertAlmostEqual(rounded["stop_line_dist_m"], 9.5)  # the line is one of the points
        self.assertAlmostEqual(rounded["ego_s"], 40.8)
        np.testing.assert_allclose(rounded["route_waypoints_ego"][:, 0], [5.8, 15.3, 30.5], atol=1e-5)
        self.assertEqual(obs["ego_s"], 40.7)
        self.assertIsNone(from_route_points(dict(obs, stop_line_dist_m=None), 1.9)["stop_line_dist_m"])

    @unittest.skipUnless((STORE / "road_r2.pt").is_file(), "no local weights")
    def test_only_networks_from_1_0_0_get_rounded_distances(self):
        path = STORE / "road_r2.pt"
        self.assertEqual(load_policy(path).route_spacing, 1.97)
        with TemporaryDirectory() as folder:
            new = Path(folder) / "new.pt"
            torch.save(dict(torch.load(path, weights_only=True), simulator=VERSION), new)
            self.assertIsNone(load_policy(new).route_spacing)

    def test_collection_runs_with_teacher_and_student(self):
        road = np.stack([np.arange(0.0, 100.5, 0.5), np.zeros(201)], axis=1)

        class World:
            def reset(self):
                self.tick = 0
                return self.look()

            def look(self):
                image = np.zeros((256, 512, 3), np.uint8)
                return dict(
                    step=self.tick, pos=(self.tick * 0.4, 0.0), heading=0.0, speed=8.0, ego_s=self.tick * 0.4, lat_err_m=0.0, geometry=Route(road),
                    bev_tracks=[], rgb_wide=image, upper_rgb=image[:96, :256], route_waypoints_ego=np.zeros((3, 4), np.float32), desire_id=0,
                    stop_line_dist_m=None, stop_required=False, traffic_light_state="none", target_speed_mps=10.0,
                )

            def step(self, *_):
                self.tick += 1
                return self.look(), self.tick == 5

            def close(self):
                pass

        student = E2ENeuralPolicy(E2EUrbanPlanner(bev_dim=ROAD_DIM))
        for beta in (1.0, 0.0):
            found = collect_dagger_rollouts([None], student, beta, np.random.default_rng(0), world_factory=lambda _: World())
            self.assertEqual({len(v) for v in found.values()}, {5})

    def test_disallow_privileged_inputs(self):
        self.assertFalse(
            KEYS & {"traffic_light_state", "actors", "sensor_depth", "truth", "scenario_id", "pedestrian", "violations", "seed"}
        )
        obs = {key: None for key in KEYS}
        self.assertEqual(policy_inputs(dict(obs, traffic_light_state="red", actors=["x"])), obs)
        self.assertEqual(OPENPILOT_KEYS, {"pair_yuv6", "speed", "desire_id", "target_speed_mps"})
        with self.assertRaises(AssertionError):
            forbidden()

    @unittest.skipUnless((STORE / "road_r0.pt").is_file(), "local simulation weights absent")
    def test_incomplete_and_modified_runs_rejected(self):
        ckpt = STORE / "road_r0.pt"
        with TemporaryDirectory() as root:
            tmp = Path(root)
            register(tmp, ckpt, per_family=1, seed=55)
            with self.assertRaises(FileExistsError):
                register(tmp, ckpt, per_family=1, seed=7)
            with self.assertRaisesRegex(ValueError, "missing or unexpected episodes"):
                aggregate(tmp)
            original, scenes, _ = read_design(tmp, ckpt)
            self.assertEqual(len(scenes), 7)
            old = {k: v for k, v in original.items() if k != "simulator"}
            for changed, message in (
                (dict(original, checkpoint_sha256="invalid"), "model changed"),
                (dict(original, source=original["source"] | {"e2e_sim/route.py": "0"}), "changed: e2e_sim/route.py"),
                (old, "simulator 1.0.0 .* tag sim-v1.0.0"),
            ):
                (tmp / "design.json").write_text(json.dumps(changed))
                with self.assertRaisesRegex(ValueError, message):
                    read_design(tmp, ckpt)

    @unittest.skipUnless((STORE / "train.json").is_file(), "local simulation roster absent")
    def test_training_seeds(self):
        selected = schedule()
        source = {x["seed"] for x in json.loads((STORE / "train.json").read_text())["scenes"]}
        self.assertFalse(source & {s.seed for s in selected})
        self.assertTrue(all(s.seed < 10000 for s in selected))
        self.assertEqual(24, sum(s.walker_s is not None for s in selected))
        self.assertTrue(any(s.walker_start > s.max_steps * 0.05 for s in selected))


if __name__ == "__main__":
    unittest.main()
