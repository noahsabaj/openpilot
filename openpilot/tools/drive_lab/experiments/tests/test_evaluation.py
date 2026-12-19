"""Guards on the paired protocol. No OpenGL driver needed."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.adapt import schedule
from experiments.aggregate import aggregate, comparison
from experiments.evaluate import KEYS, forbidden, policy_inputs, read_design, register
from experiments.train import STORE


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

    def test_disallow_privileged_inputs(self):
        self.assertFalse(
            KEYS & {"traffic_light_state", "actors", "sensor_depth", "truth", "scenario_id", "pedestrian", "violations", "seed"}
        )
        obs = {key: None for key in KEYS}
        self.assertEqual(policy_inputs(dict(obs, traffic_light_state="red", actors=["x"])), obs)
        with self.assertRaises(AssertionError):
            forbidden()

    @unittest.skipUnless((STORE / "road_r0.pt").is_file(), "local simulation weights absent")
    def test_incomplete_and_modified_runs_rejected(self):
        ckpt = STORE / "road_r0.pt"
        with TemporaryDirectory() as root:
            tmp = Path(root)
            register(tmp, ckpt, "dev", per_family=1, seed=55)
            with self.assertRaises(FileExistsError):
                register(tmp, ckpt, "dev", per_family=1, seed=7)
            with self.assertRaises(ValueError):
                aggregate(tmp)
            original, _, _ = read_design(tmp, ckpt)
            original["checkpoint_sha256"] = "invalid"
            (tmp / "design.json").write_text(json.dumps(original))
            with self.assertRaises(ValueError):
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
