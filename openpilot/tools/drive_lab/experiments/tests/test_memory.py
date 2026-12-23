"""The three arms, sequence training and hidden-walker scenes. No rendering."""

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
from openpilot.tools.e2e_sim.route import Route, encode_road
from openpilot.tools.surround_lab.bev import EgoTrack

from e2e_planner.causal import checksum
from experiments import hidden, memory_eval, memory_train
from experiments.adapt import EXTRA
from experiments.aggregate import kind_of
from experiments.memory_model import ARMS, MemoryPlanner, MemoryPolicy, fresh, load
from experiments.memory_train import KEYS, OWN, SHARED, RememberingTeacher, scenes, train
from experiments.recall import whole_drive
from experiments.train import STORE, dump, load_policy

ROAD = STORE / "road_r2.pt"
needs_road = unittest.skipUnless(ROAD.is_file(), "local simulation weights absent")


def frames(n, seed):
    g = torch.Generator().manual_seed(seed)
    images = torch.rand(n, 3, 64, 128, generator=g), torch.rand(n, 3, 48, 128, generator=g)
    return *images, torch.randn(n, 24, generator=g), torch.randn(n, 12, 15, generator=g), torch.rand(n, 12, generator=g) < 0.4, torch.ones(n)


def drive(planner, inputs):
    policy = MemoryPolicy(planner.eval(), "t")
    policy.reset(None)
    near, upper, route, tokens, mask, seen = inputs
    with torch.no_grad():
        steps = [
            policy.model(near[i : i + 1], upper[i : i + 1], route[i : i + 1], bev_tokens=tokens[i : i + 1], bev_mask=mask[i : i + 1], has_bev=seen[i : i + 1])
            for i in range(len(near))
        ]
    return torch.cat([s["accel_mps2"] for s in steps])


def awake(arm):
    planner = fresh(arm, ROAD)
    torch.manual_seed(5)
    torch.nn.init.normal_(planner.back.weight, std=0.3)
    return planner


@needs_road
class TestArms(unittest.TestCase):
    def test_all_start_as_the_parent(self):
        inputs = frames(6, 1)
        parent = load_policy(ROAD).model
        near, upper, route, tokens, mask, seen = inputs
        with torch.no_grad():
            expected = parent(near, upper, route, bev_tokens=tokens, bev_mask=mask, has_bev=seen, has_scarab=torch.zeros(6))["accel_mps2"]
        for arm in ARMS:
            self.assertLess(float((drive(fresh(arm, ROAD), inputs) - expected).abs().max()), 1e-5, arm)

    def test_same_size_and_only_memory_uses_the_past(self):
        a, b = awake("memory"), awake("erased")
        b.load_state_dict(a.state_dict())
        self.assertEqual(sum(p.numel() for p in a.parameters()), sum(p.numel() for p in b.parameters()))
        one, two = frames(8, 2), frames(8, 3)
        mixed = tuple(torch.cat([y[:7], x[7:]]) for x, y in zip(one, two, strict=True))  # another past, same last frame
        for planner, depends in ((a, True), (b, False)):
            change = float((drive(planner, one)[-1] - drive(planner, mixed)[-1]).abs())
            self.assertEqual(change > 1e-3, depends, planner.arm)

    def test_chunks_with_carried_state_equal_one_tick_at_a_time(self):
        inputs = frames(20, 4)
        for arm in ARMS:
            planner = awake(arm).eval()
            with torch.no_grad():
                z = planner.frames(*inputs)[:, None]
                first, state = planner.recur(z[:13], None)
                second, _ = planner.recur(z[13:], state)
                chunked = planner.heads(torch.cat([first, second])[:, 0])["accel_mps2"]
            self.assertLess(float((chunked - drive(planner, inputs)).abs().max()), 1e-5, arm)


@unittest.skipUnless(torch.cuda.is_available(), "trains two networks, which takes minutes without a GPU")
@needs_road
class TestLearning(unittest.TestCase):
    def test_only_memory_can_learn_to_repeat_an_early_cue(self):
        """The label depends on a flag shown for five ticks at the start of each drive."""
        rng = np.random.default_rng(0)
        data = []
        for i in range(16):
            n, cue = 80, float(i % 2)
            d = dict(
                img_n=np.zeros((n, 3, 64, 128), np.uint8), img_u=np.zeros((n, 3, 48, 128), np.uint8), route=np.zeros((n, 24), np.float32),
                bev_tok=np.zeros((n, 12, 15), np.float32), bev_msk=np.zeros((n, 12), bool), curv=np.zeros(n, np.float32),
                acc=np.full(n, -3.0 if cue else 1.5, np.float32), sig=np.zeros(n, np.int64), stop=np.full(n, cue, np.float32),
                yld=np.zeros(n, np.float32), w=np.ones(n, np.float32),
            )
            d["route"][:5, 3] = 3.0 * cue
            d["w"][:20] = 0.0
            data.append({k: torch.from_numpy(d[k]) for k in KEYS})
        real = dict(
            img_n=np.zeros((4, 3, 64, 128), np.uint8), img_u=np.zeros((4, 3, 48, 128), np.uint8), route=np.zeros((4, 24), np.float32),
            y_stop=rng.integers(0, 2, 4).astype(np.float32), y_dec=np.zeros(4, np.float32),
        )
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        final = {arm: train(fresh(arm, ROAD), data, real, epochs=40, lr=3e-4, device=device, seed=0)[-1] for arm in ("memory", "erased")}
        self.assertLess(final["memory"], 0.35 * final["erased"], final)


def seen(x, y, tag="person", misses=0, vy=0.0):
    return EgoTrack(3, tag, x, y, 0.0, vy, math.hypot(x, y), 0.0, 0.9, 6, misses, True, (), sigma_m=0.8)


def drive_past(sightings, speed=6.0):
    """Token lists for a drive at constant speed. `sightings` holds the tracks of each tick."""
    pairs = [encode_road(tracks, speed) for tracks in sightings]
    route = np.zeros((len(pairs), 24), np.float32)
    route[:, 20] = speed / 15.0
    return np.stack([p[0] for p in pairs]), np.stack([p[1] for p in pairs]), route


class TestRecall(unittest.TestCase):
    def remembered(self, tokens, mask):
        """Remembered people at each tick, as (x, y)."""
        return [[(float(r[0]) * 45, float(r[1]) * 10) for r in t[m] if r[10] == 1 and r[8] == 0] for t, m in zip(tokens, mask, strict=True)]

    def test_keeps_a_lost_person_in_place_until_passed(self):
        path = [30.0 - 0.3 * i for i in range(130)]  # 6 m/s
        inputs = drive_past([[seen(x, -5.0)] if i < 20 else [] for i, x in enumerate(path)])
        tokens, mask = whole_drive(*inputs)
        kept = self.remembered(tokens, mask)
        self.assertFalse(any(kept[:20]))  # in view, so nothing is added
        for i in range(20, 106):
            self.assertEqual(len(kept[i]), 1, i)
            self.assertAlmostEqual(kept[i][0][0], path[i], delta=0.05)
            self.assertAlmostEqual(kept[i][0][1], -5.0, delta=0.01)
        self.assertFalse(any(kept[108:]))  # behind the car
        self.assertTrue((inputs[0][30] == 0).all())  # the recording itself is untouched

    def test_a_person_who_reappears_is_not_counted_twice(self):
        sightings = [[seen(30.0 - 0.3 * i, -9.0)] for i in range(10)] + [[]] * 45 + [[seen(30.0 - 0.3 * i, -3.0)] for i in range(55, 60)]
        tokens, mask = whole_drive(*drive_past(sightings))
        self.assertEqual(mask.sum(1).max(), 1)
        self.assertFalse(any(self.remembered(tokens, mask)[55:]))

    def test_ignores_a_coasting_guess(self):
        """The tracker's extrapolation after losing someone does not move where they were last seen."""
        sightings = [[seen(30.0, -6.0)]] * 5 + [[seen(30.0, -6.0 + 0.2 * i, misses=1)] for i in range(10)] + [[]] * 5
        tokens, mask = whole_drive(*drive_past(sightings, speed=0.0))
        self.assertAlmostEqual(self.remembered(tokens, mask)[-1][0][1], -6.0, delta=0.01)

    def test_changes_nothing_without_a_person(self):
        inputs = drive_past([[seen(30.0, 1.0, tag="vehicle")]] * 10 + [[]] * 10)
        tokens, mask = whole_drive(*inputs)
        np.testing.assert_array_equal(tokens, inputs[0])
        np.testing.assert_array_equal(mask, inputs[1])

    def test_forgets_in_the_end_and_keeps_two_people_apart(self):
        sightings = [[seen(30.0, -6.0), seen(34.0, 7.0)]] * 5 + [[]] * 220
        kept = self.remembered(*whole_drive(*drive_past(sightings, speed=0.0)))
        self.assertEqual(len(kept[50]), 2)
        self.assertEqual(len(kept[-1]), 0)

    @needs_road
    def test_a_live_drive_sees_what_training_saw(self):
        sightings = [[seen(30.0 - 0.3 * i, -5.0)] if i < 6 else [] for i in range(14)]
        tokens, mask, route = drive_past(sightings)
        near, upper, *_ = frames(14, 6)
        live = (near, upper, *map(torch.from_numpy, (route, tokens, mask)), torch.ones(14))
        planner = awake("recall").eval()
        fixed = [torch.from_numpy(a) for a in whole_drive(tokens, mask, route)]
        with torch.no_grad():
            z, _ = planner.recur(planner.frames(near, upper, live[2], *fixed, torch.ones(14))[:, None], None)
            trained = planner.heads(z[:, 0])["accel_mps2"]
        self.assertLess(float((trained - drive(planner, live)).abs().max()), 1e-5)
        planner.arm = "erased"
        self.assertGreater(float((trained - drive(planner, live)).abs().max()), 1e-3)  # and it matters

    def test_a_full_list_makes_room(self):
        crowd = [seen(10.0 + 2 * i, 6.0, tag="vehicle") for i in range(12)]
        tokens, mask = whole_drive(*drive_past([[seen(20.0, -5.0)]] * 3 + [crowd], speed=0.0))
        self.assertEqual(len(self.remembered(tokens, mask)[-1]), 1)
        self.assertTrue(mask[-1].all())


class TestScenes(unittest.TestCase):
    def test_walkers_are_visible_then_hidden_then_appear(self):
        spans = []
        for s in hidden.suite("dev", 11, 120):
            kind = kind_of(s.scenario_id)
            if kind == "empty":
                self.assertIsNone(s.walker_s)
                self.assertGreater(s.line_s, 40)
            if kind != "emerge":
                continue
            self.assertEqual(hidden.lateral(s, 0.0), hidden.WAIT_M)
            self.assertEqual(hidden.lateral(s, 38.0), hidden.STAND_M)  # waits behind the vehicle
            self.assertLess(hidden.lateral(s, 38.0, 30.0), 0)  # and crosses once released
            lost, back = hidden.hidden_for(s)
            self.assertGreater(lost, 2.0)  # in plain view first
            spans.append(back - lost)
        self.assertGreater(min(spans), 0.9)  # longer than the tracker remembers
        self.assertLess(max(spans), 3.0)

    @unittest.skipUnless((STORE / "train.json").is_file() and (EXTRA / "scenes.json").is_file(), "local training rosters absent")
    def test_training_worlds_are_new_and_shared_by_every_arm(self):
        a, b = scenes("shared"), scenes("own")
        self.assertFalse({s.seed for s in a} & {s.seed for s in b})
        self.assertEqual(len(a), SHARED["hidden"])
        self.assertEqual(len(b), OWN["hidden"] + OWN["crossing"] + 6 * OWN["other"])


class TestTeacher(unittest.TestCase):
    def scene(self, tracks, x=12.0, y=-4.0):
        line = np.column_stack([np.linspace(0, 120, 241), np.zeros(241)])
        return dict(
            step=0, speed=7.0, pos=(0.0, 0.0), heading=0.0, ego_s=0.0, route=line, route_s=line[:, 0], geometry=Route(line), bev_tracks=tracks,
            desire_id=0, target_speed_mps=7.0, stop_line_dist_m=None, stop_required=False, traffic_light_state="none",
        ), SimpleNamespace(spec=SimpleNamespace(walker_s=x), custom_npcs=[dict(obj=SimpleNamespace(position=(x, y)))])

    def test_uses_a_hidden_walker_only_after_the_camera_confirmed_them(self):
        person = EgoTrack(3, "person", 12.0, -4.0, 0.0, 0.0, 12.6, 0.0, 0.9, 4, 0, True, (), sigma_m=0.8, age_s=0.0, visibility="observed")
        unseen, world = self.scene([])
        teacher = RememberingTeacher()
        teacher.reset(None)
        teacher.attach(world)
        self.assertGreater(teacher.step(unseen).accel_mps2, -0.1)
        seen, _ = self.scene([person])
        self.assertLess(teacher.step(seen).accel_mps2, -0.5)
        again, _ = self.scene([])
        self.assertLess(teacher.step(again).accel_mps2, -0.5)

    def test_does_not_know_when_a_hidden_walker_moves(self):
        person = EgoTrack(3, "person", 12.0, -4.0, 0.0, 0.0, 12.6, 0.0, 0.9, 4, 0, True, (), sigma_m=0.8, age_s=0.0, visibility="observed")
        answers = []
        for lateral in (-4.0, -3.0):  # stays, or has started toward the lane
            seen, world = self.scene([person])
            teacher = RememberingTeacher()
            teacher.reset(None)
            teacher.attach(world)
            teacher.step(seen)
            unseen, moved = self.scene([], y=lateral)
            teacher.world = moved
            answers.append(teacher.step(unseen).accel_mps2)
        self.assertEqual(*answers)

    def test_passes_a_hidden_walker_slowly_without_stopping(self):
        person = EgoTrack(3, "person", 5.0, -4.0, 0.0, 0.0, 6.4, 0.0, 0.9, 4, 0, True, (), sigma_m=0.8, age_s=0.0, visibility="observed")
        seen, world = self.scene([person], x=5.0)
        teacher = RememberingTeacher()
        teacher.reset(None)
        teacher.attach(world)
        teacher.step(seen)
        for speed, sign in ((6.0, -1), (0.0, 1)):
            unseen, _ = self.scene([], x=5.0)
            self.assertGreater(sign * teacher.step(dict(unseen, speed=speed)).accel_mps2, 0.5)

    def test_a_different_person_does_not_reveal_the_walker(self):
        other = EgoTrack(4, "person", 30.0, 6.0, 0.0, 0.0, 30.6, 0.0, 0.9, 4, 0, True, (), sigma_m=0.8, age_s=0.0, visibility="observed")
        obs, world = self.scene([other])
        teacher = RememberingTeacher()
        teacher.reset(None)
        teacher.attach(world)
        teacher.step(obs)
        self.assertFalse(teacher.known)
        self.assertTrue(math.isfinite(teacher.step(obs).accel_mps2))


def recorded(path, scene, student="a"):
    """A tiny drive and its record."""
    np.savez(path, **{k: np.zeros(3) for k in KEYS})
    dump(path.with_suffix(".json"), dict(scene, simulator=VERSION, student=student, sha256=checksum(path), errors=dict(collision=False)))


def inline(tasks, work, jobs, logs):
    """`workers.each` without forking."""
    for _, task in tasks:
        work(task)
    return []


class TestRecords(unittest.TestCase):
    def test_drives_must_match_their_records(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "own").mkdir()
            for path in [root / f"camera_{i:03d}.npz" for i in range(40)] + [root / "own/scene_000.npz"]:
                recorded(path, dict(seed=1, scenario_id="x"))
            dump(root / "scenes.json", {})
            with mock.patch.multiple(memory_train, ROUNDS=(), EXTRA=root):
                with self.assertRaisesRegex(ValueError, "scenes.json belongs to simulator 1.0.0"):
                    memory_train.drives([root / "own"])
                dump(root / "scenes.json", dict(simulator=VERSION))
                data, digest = memory_train.drives([root / "own"])
                self.assertEqual(len(data), 41)
                np.savez(root / "own/scene_000.npz", **{k: np.ones(3) for k in KEYS})
                with self.assertRaises(ValueError):
                    memory_train.drives([root / "own"])
                recorded(root / "own/scene_000.npz", dict(seed=1, scenario_id="x"))
                self.assertEqual(memory_train.drives([root / "own"])[1], digest)

    def test_collection_refuses_drives_from_another_plan(self):
        plan = hidden.suite("train", 5, 2)
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "student.pt").write_text("weights")
            stamp = checksum(root / "student.pt")
            stubs = dict(scenes=lambda _: plan, policy=lambda _: None, is_memory_checkpoint=lambda _: True)
            with (
                mock.patch.multiple(memory_train, **stubs), mock.patch.object(hidden, "install"), mock.patch("experiments.simulate.prepare"),
                mock.patch("experiments.workers.each", inline), redirect_stdout(StringIO()),
                mock.patch.object(memory_train, "drive", lambda *_: ({"acc": np.zeros(2)}, dict(errors=dict(collision=False)))),
            ):
                for name, change in (("good", {}), ("seed", dict(seed=1)), ("id", dict(scenario_id="other"))):
                    (root / name).mkdir()
                    recorded(root / name / "scene_000.npz", dict(seed=plan[0].seed, scenario_id=plan[0].scenario_id) | change, stamp)
                memory_train.collect(root / "good", "shared", root / "student.pt", 1)
                self.assertTrue((root / "good/scene_001.json").exists())
                recorded(root / "good/scene_002.npz", dict(seed=1, scenario_id="left over"), stamp)
                for name in ("seed", "id", "good"):
                    with self.assertRaises(ValueError, msg=name):
                        memory_train.collect(root / name, "shared", root / "student.pt", 1)

    def test_an_interrupted_fit_leaves_no_checkpoint(self):
        with TemporaryDirectory() as folder:
            root, out = Path(folder), Path(folder) / "models/memory-1.pt"
            (root / "parent.pt").touch()
            stubs = dict(
                drives=lambda _: ([dict(acc=[0.0])], "digest"), is_memory_checkpoint=lambda _: False, fresh=lambda *_: MemoryPlanner("memory"),
                load_real_av2_cotrain=dict, train=lambda *_, **__: [0.1],
            )
            with mock.patch.multiple(memory_train, **stubs), redirect_stdout(StringIO()):
                with mock.patch.object(memory_train, "dump", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
                    memory_train.fit("memory", 1, root / "parent.pt", [], out, 1, 1e-4)
                self.assertFalse(out.exists())
                memory_train.fit("memory", 1, root / "parent.pt", [], out, 1, 1e-4)
            record = json.loads(out.with_suffix(".json").read_text())
            self.assertEqual((record["sha256"], record["data_sha256"]), (checksum(out), "digest"))
            self.assertEqual(load(out).arm, "memory")
            self.assertEqual({p.name for p in out.parent.iterdir()}, {"memory-1.pt", "memory-1.json"})


class TestEvaluation(unittest.TestCase):
    def test_results_belong_to_one_checkpoint(self):
        ran = []

        def run_case(driver, spec, *_):
            ran.append((driver, spec.scenario_id))
            return dict(scenario_id=spec.scenario_id, luma_b64=""), []

        with TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ("a", "b"):
                (root / name).mkdir()
                (root / name / "m-1.pt").write_text(name)
            one, two = root / "a/m-1.pt", root / "b/m-1.pt"
            stubs = dict(policy=lambda p: p, is_memory_checkpoint=lambda _: True, development=lambda _: hidden.suite("dev", 11, 3))
            with (
                mock.patch.multiple(memory_eval, **stubs), mock.patch.object(hidden, "install"), mock.patch("experiments.simulate.prepare"),
                mock.patch("experiments.workers.each", inline), mock.patch.object(memory_eval.evaluate, "run_case", run_case),
                mock.patch.object(hidden.HiddenWorld, "latest", SimpleNamespace(speed_at_line=None, confirmed_before_hiding=0)),
                redirect_stdout(StringIO()),
            ):
                go = lambda *models: memory_eval.run(models, ["hidden"], 1, root / "out", 1, (0, 1))  # noqa: E731
                with self.assertRaises(ValueError):
                    go(one, two)
                go(one)
                go(one)
                self.assertEqual(len(ran), 3)
                with self.assertRaises(ValueError):
                    go(two)
                self.assertEqual({r["checkpoint_sha256"] for r in memory_eval.results(root / "out")}, {checksum(one)})

                path = sorted((root / "out").glob("*.json"))[0]
                item = json.loads(path.read_text())
                del item["simulator"]
                dump(path, item)
                for use in (lambda: go(one), lambda: list(memory_eval.results(root / "out"))):
                    with self.assertRaisesRegex(ValueError, "simulator 1.0.0"):  # neither skipped nor counted
                        use()

    def test_publishing_refuses_other_episodes(self):
        row = dict(scenario_id="hidden-gone-1", family="", repeat=0, full_pass=True, collision=False, timeout=False, steps=9, confirmed_before_hiding=0)
        with TemporaryDirectory() as folder, mock.patch.object(memory_eval, "kind_of", lambda _: "gone"):
            out, target = Path(folder) / "eval", Path(folder) / "results.json"
            out.mkdir()
            dump(out / "m.json", dict(simulator=VERSION, model="m", checkpoint_sha256="a", set="hidden", result=row, history=[]))
            stored = [dict(model="m", scenes_of="gone")]
            good = dict(simulator=VERSION, models=dict(m="a"), rows=stored)
            for change in (dict(models=dict(m="b")), dict(rows=[*stored, dict(model="n", scenes_of="gone")]), dict(simulator="1.0.0")):
                dump(target, good | change)
                with self.assertRaises(ValueError):
                    memory_eval.publish(out, target)
            dump(target, good)
            memory_eval.publish(out, target)
            self.assertEqual(json.loads(target.read_text())["rows"][0]["scenes"], 1)

    def test_slowest_speed_beside_an_empty_vehicle(self):
        scene = next(s for s in memory_eval.development("hidden") if kind_of(s.scenario_id) == "empty")
        with TemporaryDirectory() as folder:
            for k, slowest in enumerate((3.0, 3.0, 6.0)):
                points = ((-21.0, 1.0), (-19.0, 6.5), (0.0, slowest), (4.0, 6.5), (6.0, 1.0))  # slower outside the stretch
                history = [[i, speed, scene.line_s + s, 0, 0, 0, 0, None, "none", "nn_drive"] for i, (s, speed) in enumerate(points)]
                row = dict(
                    scenario_id=scene.scenario_id, family="", repeat=k, full_pass=True, collision=False, timeout=False, steps=9, confirmed_before_hiding=0,
                )
                item = dict(simulator=VERSION, model="m", checkpoint_sha256="a", set="hidden", result=row, history=history)
                dump(Path(folder) / f"m_{k}.json", item)
            found = memory_eval.tally(Path(folder))["m", "empty"]
        self.assertEqual((found["slowest_mean"], found["slowest_median"]), (4.0, 3.0))
        self.assertAlmostEqual(found["not_slowed"], 100 / 3)


if __name__ == "__main__":
    unittest.main()
