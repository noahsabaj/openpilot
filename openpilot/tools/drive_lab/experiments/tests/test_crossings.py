"""Crossing suite, roster and teacher checks. No rendering."""

import json
import math
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch
from openpilot.tools.e2e_sim import VERSION
from openpilot.tools.e2e_sim.challenge import SEED_RANGES
from openpilot.tools.e2e_sim.route import Route
from openpilot.tools.surround_lab.bev import EgoTrack

from e2e_planner.causal import checksum
from e2e_planner.train_dagger import train_round
from experiments import crossing_train
from experiments.adapt import EXTRA, CrossingLabels
from experiments.aggregate import kind_of
from experiments.crossing_train import MODELS, PARENT, ROUNDS, driving_loss, require_same_drive, roster, train, used_seeds
from experiments.crossings import KINDS, NEVER, arrival, suite
from experiments.train import STORE, dump, load_policy

ROAD = STORE / "road_r2.pt"


def walker(x, y, vy, hits=5):
    return EgoTrack(1, "person", x, y, 0.0, vy, math.hypot(x, y), 0.0, 0.9, hits, 0, hits >= 2, (), sigma_m=0.8, age_s=0.0, visibility="observed")


def observation(track, speed, step=0):
    line = np.column_stack([np.linspace(0, 120, 241), np.zeros(241)])
    return dict(
        step=step, speed=speed, pos=(0.0, 0.0), heading=0.0, ego_s=0.0, route=line, route_s=line[:, 0], geometry=Route(line),
        bev_tracks=[track], desire_id=0, target_speed_mps=10.0, stop_line_dist_m=None, stop_required=False, traffic_light_state="none",
    )


class TestSuite(unittest.TestCase):
    def test_reproducible_balanced_and_in_range(self):
        scenes = suite("dev", 17, 60)
        self.assertEqual(scenes, suite("dev", 17, 60))
        lo, hi = SEED_RANGES["dev"]
        self.assertTrue(all(lo <= s.seed < hi for s in scenes))
        self.assertEqual(len({s.seed for s in scenes}), 60)
        for kind in set(KINDS):
            sides = [s.walker_side for s in scenes if kind_of(s.scenario_id) == kind.replace("_", "")]
            self.assertEqual(sum(sides), 0, kind)

    def test_paused_walker_restarts_while_the_car_is_close(self):
        for s in suite("dev", 23, 120):
            if kind_of(s.scenario_id) != "pause":
                continue
            restart = s.walker_start + 2.0 / s.walker_speed + s.walker_pause
            self.assertGreaterEqual(s.walker_pause, 0.3)
            self.assertGreaterEqual(restart, arrival(s, 28.0) - 0.01)
            self.assertLessEqual(restart, max(arrival(s, 10.0), 0.05 + 2.0 / s.walker_speed + 0.3) + 0.01)

    def test_controls_never_enter_the_lane(self):
        for s in suite("dev", 29, 60):
            if kind_of(s.scenario_id) in ("standnear", "standfar"):
                self.assertGreater(max(s.walker_start, s.walker_pause), s.max_steps * 0.05)
                self.assertEqual(NEVER, max(s.walker_start, s.walker_pause))


@unittest.skipUnless((STORE / "train.json").is_file() and (EXTRA / "scenes.json").is_file(), "local training rosters absent")
class TestRoster(unittest.TestCase):
    def test_training_worlds_are_new_and_never_shared(self):
        seen = used_seeds()
        for k in range(len(ROUNDS)):
            seeds = {s.seed for s in roster(k)}
            self.assertEqual(len(seeds), ROUNDS[k][1] + sum(ROUNDS[k][2].values()))
            self.assertFalse(seeds & seen)
            seen |= seeds


class TestRecipe(unittest.TestCase):
    def test_each_round_continues_the_one_before(self):
        expected = ((PARENT, "c0.pt", 2.0e-4), (MODELS / "c0.pt", "c1.pt", 1.2e-4), (MODELS / "c1.pt", "c2.pt", 1.2e-4))
        for k, (parent, out, lr) in enumerate(expected):
            with mock.patch("sys.argv", ["crossing_train", "fit", "--round", str(k)]), mock.patch.object(crossing_train, "fit") as fit:
                crossing_train.main()
            fit.assert_called_once_with(k, parent, MODELS / out, 14, lr)

    def test_a_recorded_drive_must_be_the_planned_one(self):
        with TemporaryDirectory() as folder:
            path, scene = Path(folder) / "scene_000.npz", dict(seed=3001, scenario_id="train-pause-000")
            np.savez(path, acc=np.zeros(3))
            dump(path.with_suffix(".json"), dict(scene, student="a", sha256=checksum(path)))
            with self.assertRaisesRegex(ValueError, "simulator 1.0.0"):  # the same numbers named another world then
                require_same_drive(path, scene, "a")
            dump(path.with_suffix(".json"), dict(scene, simulator=VERSION, student="a", sha256=checksum(path)))
            require_same_drive(path, scene, "a")
            for other, student in ((scene, "b"), (dict(scene, seed=3002), "a"), (dict(scene, scenario_id="train-pause-001"), "a")):
                with self.assertRaises(ValueError):
                    require_same_drive(path, other, student)
            np.savez(path, acc=np.ones(3))
            with self.assertRaises(ValueError):
                require_same_drive(path, scene, "a")

    def test_a_plan_is_never_replaced(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "round0/scenes.json"
            worlds = {0: suite("train", 1, 2)}
            with mock.patch.multiple(crossing_train, HOME=Path(folder), roster=lambda k: worlds[k]):
                crossing_train.register(0)
                saved = path.read_bytes()
                crossing_train.register(0)
                worlds[0] = suite("train", 2, 2)
                with self.assertRaisesRegex(ValueError, "inputs changed"):
                    crossing_train.register(0)
                self.assertEqual(path.read_bytes(), saved)
                old = {k: v for k, v in json.loads(saved).items() if k != "simulator"}
                dump(path, old)
                for action in (lambda: crossing_train.register(0), lambda: crossing_train.collect(0, path, 1, (0, 1))):
                    with self.assertRaisesRegex(ValueError, "tag sim-v1.0.0"):
                        action()
                self.assertEqual(json.loads(path.read_text()), old)

    def test_an_interrupted_fit_leaves_no_checkpoint(self):
        with TemporaryDirectory() as folder:
            root, out = Path(folder), Path(folder) / "models/c0.pt"
            (root / "round0").mkdir()
            dump(root / "round0/scenes.json", dict(simulator=VERSION, scenes=[]))
            dump(root / "scenes.json", dict(simulator=VERSION))
            dump(root / "train.json", dict(scenes=[dict(family="other")] * 119))
            for i in range(119):
                (root / f"scene_{i:03d}.npz").touch()
            (root / "parent.pt").touch()
            stubs = dict(
                HOME=root, STORE=root, EXTRA=root, load=lambda *_: [], merge_buffers=lambda _: dict(acc=[0.0]), load_real_av2_cotrain=dict,
                load_policy=lambda _: SimpleNamespace(model=torch.nn.Linear(1, 1)), train=lambda *_, **__: dict(total_loss=0.1),
            )
            with mock.patch.multiple(crossing_train, **stubs), redirect_stdout(StringIO()):
                with self.assertRaisesRegex(ValueError, "train.json belongs to simulator 1.0.0"):
                    crossing_train.fit(0, root / "parent.pt", out, 1, 1e-4)
                dump(root / "train.json", dict(simulator=VERSION, scenes=[dict(family="other")] * 119))
                with mock.patch.object(crossing_train, "dump", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
                    crossing_train.fit(0, root / "parent.pt", out, 1, 1e-4)
                self.assertFalse(out.exists())
                crossing_train.fit(0, root / "parent.pt", out, 1, 1e-4)
                self.assertEqual(json.loads(out.with_suffix(".json").read_text())["sha256"], checksum(out))
                self.assertEqual(torch.load(out, weights_only=True)["round"], "c0")
                self.assertEqual({p.name for p in out.parent.iterdir()}, {"c0.pt", "c0.json"})


class TestTraining(unittest.TestCase):
    def test_loss_is_the_same_for_drives_and_for_frames(self):
        g = torch.Generator().manual_seed(0)
        out = {k: torch.randn(5, 3, generator=g) for k in ("curv_left", "accel_mps2", "stop_logit", "yield_logit")}
        out["signal_logits"] = torch.randn(5, 3, 4, generator=g)
        b = {k: torch.rand(5, 3, generator=g) - 0.5 for k in ("curv", "acc", "stop", "yld")} | {"sig": torch.randint(0, 4, (5, 3), generator=g)}
        flat = driving_loss({k: v.flatten(0, 1) for k, v in out.items()}, {k: v.flatten() for k, v in b.items()})
        torch.testing.assert_close(driving_loss(out, b), flat.view(5, 3), rtol=0, atol=0)

    @unittest.skipUnless(ROAD.is_file(), "local simulation weights absent")
    def test_gpu_resident_training_matches_the_original_loop(self):
        rng = np.random.default_rng(0)
        n, m = 70, 24

        def images(k, h):
            return rng.integers(0, 255, (k, 3, h, 128), dtype=np.uint8)

        def real(*shape):
            return rng.normal(size=shape).astype(np.float32)

        sim = dict(
            img_n=images(n, 64), img_u=images(n, 48), bev_tok=real(n, 12, 15), bev_msk=rng.random((n, 12)) < 0.4, route=real(n, 24),
            curv=real(n) * 0.05, acc=real(n), sig=rng.integers(0, 4, n), stop=(rng.random(n) < 0.3).astype(np.float32),
            yld=(rng.random(n) < 0.3).astype(np.float32), w=rng.uniform(1, 8, n).astype(np.float32),
        )
        av2 = dict(img_n=images(m, 64), img_u=images(m, 48), route=real(m, 24), y_stop=(rng.random(m) < 0.5).astype(np.float32), y_dec=abs(real(m)))
        results = []
        for run in (train_round, train):
            torch.manual_seed(3)
            model = load_policy(ROAD).model
            loss = run(model, sim, av2, epochs=2, lr=2e-4, device=torch.device("cpu"), seed=9)
            results.append((loss, torch.cat([p.detach().flatten() for p in model.parameters()])))
        before = torch.cat([p.detach().flatten() for p in load_policy(ROAD).model.parameters()])
        moved = (results[0][1] - before).abs().max()
        self.assertGreater(float(moved), 1e-5)
        self.assertLess(float((results[0][1] - results[1][1]).abs().max()), 1e-6)
        self.assertEqual(results[0][0], results[1][0])


class TestTeacher(unittest.TestCase):
    def accel(self, *args, speed=9.7):
        teacher = CrossingLabels()
        teacher.reset(SimpleNamespace())
        return teacher.step(observation(walker(*args), speed)).accel_mps2

    def test_slows_for_someone_standing_beside_the_lane(self):
        self.assertLess(self.accel(18.0, -4.0, 0.0), -1.0)

    def test_does_not_stop_for_someone_who_stays_put(self):
        self.assertGreater(self.accel(12.0, -4.0, 0.0, speed=3.0), 0.5)

    def test_brakes_hard_once_they_step_out(self):
        self.assertLess(self.accel(12.0, -3.4, 1.2), -3.0)

    def test_ignores_someone_far_from_the_road(self):
        self.assertGreater(self.accel(18.0, -12.0, 0.0), -0.1)


if __name__ == "__main__":
    unittest.main()
