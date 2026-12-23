"""Scoring on a made-up but complete result set, and the plan and its worker tasks. Nothing is driven."""

import csv
import json
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stdout
from dataclasses import asdict
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from unittest import mock

from openpilot.tools.e2e_sim import VERSION

from e2e_planner.causal import checksum
from experiments import benchmark
from experiments.aggregate import FAILURES, LABELS

CAMERAS = ("FRONT", "FRONT_LEFT", "LEFT", "REAR_LEFT", "REAR_RIGHT", "RIGHT", "FRONT_RIGHT")
LIGHTS = ("red", "turns_red", "red", "turns_red", "turns_green")
KINDS = ("pause", "standnear", "pause", "steady", "pause", "standfar")


def world(name, family, seed, light="none"):
    return dict(scenario_id=name, family=family, seed=seed, light=light, weather="clear", max_steps=600)


SCENES = [
    world(f"test-{i}-{j:03d}", family, 20000 + 10 * j + i, LIGHTS[j] if family == "signal_intersection" else "none")
    for j in range(5)
    for i, family in enumerate(LABELS)
] + [world(f"test-{kind}-{j:03d}", "pedestrian_crossing", 30000 + j) for j, kind in enumerate(KINDS)]
FAILED = {
    ("current-seven", "test-1-000"): "red_light_run",
    ("current-seven", "test-2-001"): "collision",
    ("current-seven", "test-3-002"): "timeout",
    ("current-seven", "test-pause-000"): "collision",
    ("fixed-front", "test-2-001"): "collision",
}
LINE = {("fixed-seven", "red"): "green", ("fixed-seven", "turns_red"): "green", ("current-seven", "red"): "green", ("current-seven", "turns_red"): "yellow"}


def failure(driver, scene):
    if driver == "blind":
        looks = scene["light"] in ("none", "turns_green") and scene["family"] in ("signal_intersection", "highway_curve", "urban_route_turns")
        return None if looks or "stand" in scene["scenario_id"] else "collision"
    if driver == "openpilot":
        return "off_road"
    return FAILED.get((driver, scene["scenario_id"]))


def result(driver, scene):
    """What `run_case` returns, or what a worker saves for the blind driver."""
    failed, steps = failure(driver, scene), 401 if driver.startswith("fixed") else 381
    checks = dict(
        stop_needed=scene["light"] in ("red", "turns_red"), light_at_line=LINE.get((driver, scene["light"])), yielded_to=int(driver == "fixed-seven"),
        post_encroachment_s=1.5, max_hold_ticks=12 if driver.startswith("fixed") else 0, pedestrian_clearance_m=0.5 if driver == "current-seven" else 2.0,
    )
    row = {k: scene[k] for k in ("scenario_id", "seed")} | dict(steps=steps, full_pass=failed is None, **{k: k == failed for k in FAILURES}, checks=checks)
    if driver == "blind":
        return row
    arm = benchmark.DRIVERS[driver][1]
    seen = dict(sim=(), openpilot=(), seven=CAMERAS, forward=("FRONT", "FRONT_LEFT", "FRONT_RIGHT"), front=("FRONT",))[arm]
    exposures = steps + 1 if arm == "openpilot" else 1 + steps // 4
    return row | dict(
        arm=arm,
        family=scene["family"],
        weather=scene["weather"],
        start_xy=[5.0, 0.0],
        route_sha256=str(scene["seed"]),
        goal_m=100.0,
        arrived=failed in (None, "red_light_run", "stop_sign_miss"),
        exposures=exposures,
        captures={c: steps + 1 if c == "FRONT" else exposures for c in (CAMERAS[:1] if arm == "openpilot" else CAMERAS)},
        detections={c: int(c in seen) for c in CAMERAS} if seen else {},
        perception_ms=dict(p50=1.0) if seen else None,
    )


def edit(path, change):
    item = json.loads(path.read_text())
    change(item["result"])
    path.write_text(json.dumps(item))


class Scratch(unittest.TestCase):
    """A benchmark folder of its own, with a plan for the worlds above."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.home = self.root / "benchmark"
        self.home.mkdir()
        (self.root / "m.pt").write_text("weights")
        patch = mock.patch.multiple(benchmark, RUN=self.root, HOME=self.home)
        patch.start()
        self.addCleanup(patch.stop)
        self.plan = dict(
            simulator=VERSION, seed=1, source={}, questions=benchmark.QUESTIONS, scenes=SCENES,
            validity=[dict(group="stop_yield_cross", worlds=5, blind_failed=4, reference_passed=5)],
            models={name: dict(path=str(self.root / "m.pt"), sha256=checksum(self.root / "m.pt")) for name in benchmark.MODELS},
        )
        self.save(self.plan)

    def save(self, plan):
        (self.home / "design.json").write_text(json.dumps(plan))


class Scoring(Scratch):
    def setUp(self):
        super().setUp()
        self.stamp = checksum(self.home / "design.json")
        for driver, scene in benchmark.entries(self.plan):
            path = benchmark.episode(driver, scene)
            path.parent.mkdir(parents=True, exist_ok=True)
            row = result(driver, scene)
            history = [] if driver == "blind" else [[tick] for tick in range(0, row["steps"], 4)]
            path.write_text(json.dumps(dict(design=self.stamp, driver=driver, result=row, history=history)))

    def test_totals_and_answers(self):
        found = benchmark.tally()[0]
        self.assertEqual(found["episodes"], 35 * 10 + 6 * 3)
        counts = found["counts"]
        general = {driver: c["full_pass"] for driver, c in counts["general"].items()}
        others = dict.fromkeys(("current-sim", "current-forward", "current-front", "fixed-seven", "fixed-sim", "fixed-forward"), 35)
        self.assertEqual(general, others | {"current-seven": 32, "fixed-front": 34, "openpilot": 0, "blind": 11})
        self.assertEqual((counts["stop_light"]["blind"]["worlds"], counts["go_light"]["blind"]["full_pass"]), (4, 1))
        self.assertEqual({counts["must_look"][d]["worlds"] for d in benchmark.DRIVERS}, {24})
        self.assertEqual((counts["must_look"]["blind"]["full_pass"], counts["must_look"]["current-seven"]["full_pass"]), (0, 22))
        self.assertEqual(set(counts["pause"]), {"current-seven", "fixed-seven", "blind"})
        self.assertEqual([counts["pause"][d]["collision"] for d in ("current-seven", "fixed-seven", "blind")], [1, 0, 3])
        self.assertEqual((counts["pause"]["current-seven"]["walker_within_1m"], counts["pause"]["fixed-seven"]["walker_closest_m"]), (3, 2.0))
        self.assertEqual((found["added_seconds"]["pause"], found["added_seconds"]["general"]), (1.0, 1.0))
        self.assertEqual(found["stop_signs"]["fixed-seven"], dict(let_someone_pass=5, median_gap_s=1.5))
        self.assertEqual(found["stop_signs"]["current-seven"]["let_someone_pass"], 0)
        self.assertEqual(found["red_lights"]["fixed-seven"], dict(passed=4, after_stopping=4, on_yellow=0, slowed_until_green=0))
        self.assertEqual(found["red_lights"]["current-seven"], dict(passed=3, after_stopping=0, on_yellow=2, slowed_until_green=1))
        self.assertEqual(sorted(found["failures"]["current-seven"]), ["test-1-000", "test-2-001", "test-3-002", "test-pause-000"])

        answers = {a["question"]: a for a in found["answers"]}
        self.assertEqual(len(answers), len(benchmark.QUESTIONS))
        points = [(a["worlds"], a["points"]) for a in found["answers"]]
        self.assertEqual(points[:4], [(35, 8.571), (4, -25.0), (5, -20.0), (3, -33.333)])
        self.assertEqual(points[-2:], [(30, 100.0), (30, 93.333)])  # nobody expects openpilot to know about a stop sign
        self.assertEqual(answers["Passes of the fixed policy, seven cameras minus front only"]["points"], 2.857)
        self.assertEqual(answers["Passes of the current policy, seven cameras minus simulator tracks"]["points"], -8.571)
        first = found["answers"][0]
        self.assertEqual(sorted(first["only_driver"]), ["test-1-000", "test-2-001", "test-3-002"])
        self.assertEqual(first["only_against"], [])
        self.assertTrue(all(a["low"] <= a["points"] <= a["high"] for a in found["answers"]))
        self.assertEqual(found, benchmark.tally()[0])

    def test_nothing_missing_altered_or_unplanned_is_scored(self):
        path = self.home / "episodes/fixed-seven/test-2-001.json"
        saved = path.read_text()

        def refused(message):
            with self.assertRaisesRegex(ValueError, message):
                benchmark.tally()
            path.write_text(saved)
            benchmark.tally()

        path.unlink()
        refused("1 of 368 episodes are missing, such as fixed-seven/test-2-001.json")
        edit(path, lambda row: row.update(collision=True))
        refused("invalid pass")
        edit(path, lambda row: row.update(seed=1))
        refused("incorrect scene")
        edit(path, lambda row: row.update(route_sha256="another road"))
        refused("scenario mismatch test-2-001 route_sha256")
        path.write_text(json.dumps(json.loads(saved) | dict(design="0")))
        refused("another design")
        path.write_text(json.dumps(json.loads(saved) | dict(history=[[0]])))
        refused("invalid trace")
        blind = self.home / "episodes/blind/test-1-000.json"
        kept = blind.read_text()
        edit(blind, lambda row: row.update(full_pass=True))
        with self.assertRaisesRegex(ValueError, "contradicts itself"):
            benchmark.tally()
        blind.write_text(kept)
        extra = path.with_name("test-2-099.json")
        extra.write_text(saved)
        with self.assertRaisesRegex(ValueError, "not registered"):
            benchmark.tally()
        extra.unlink()
        (self.root / "m.pt").write_text("other weights")
        with self.assertRaisesRegex(ValueError, "model changed"):
            benchmark.tally()

    def test_report(self):
        (self.root / "crossing-test").mkdir()
        old = {name: dict(current=dict(n=20, passed=7), fixed=dict(n=20, passed=19)) for name in (*LABELS, *KINDS)}
        (self.root / "crossing-test/results.json").write_text(json.dumps(dict(groups=old)))
        with redirect_stdout(StringIO()):
            benchmark.score()
        text = (self.home / "report.md").read_text()
        self.assertIn("# Driving benchmark, simulator " + VERSION, text)
        self.assertIn("fixed policy passed 35 of 35 new simulated worlds.\nThe current one passed 32.", text)
        self.assertIn("The difference is +8.6 percentage points (95% interval ", text)
        self.assertIn("| Current, seven cameras | 32/35 | 22/24 | 1 | 1 | 0 | 0 | 1 |", text)
        self.assertIn("| Stock openpilot | 0/35 | 0/24 | 0 | 0 | 0 | 35 | 0 |", text)
        self.assertIn("| Signals that need a stop | 3/4 | 4/4 | 0/4 | 0/4 |", text)
        self.assertIn("| Collisions with walkers who pause, fixed minus current | 3 | -33.3 | ", text)
        self.assertIn("| Fixed, seven cameras | 0 | 5 | 1.50 s |", text)
        self.assertIn("| Pauses, then steps out | 3 | 3 | 1 | 0 | 3 | 0 | +1.0 s |", text)
        self.assertIn("| Current, seven cameras | 3/4 | 1 | 0 | 1 | 2 |", text)
        self.assertIn("| Stop signs with cross traffic | 5 | 4 | 5 |", text)
        self.assertIn("The old and new scores cannot be compared.", text)
        self.assertIn(f"| World | 1.0.0 current | 1.0.0 fixed | {VERSION} current | {VERSION} fixed |", text)
        self.assertIn("| Stop signs with cross traffic | 7/20 | 19/20 | 4/5 | 5/5 |", text)
        self.assertIn(self.stamp, text)
        self.assertEqual(json.loads((self.home / "results.json").read_text()), benchmark.tally()[0])
        with (self.home / "episodes.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 368)
        row = next(r for r in rows if (r["driver"], r["scenario_id"]) == ("current-seven", "test-1-000"))
        shown = [row[k] for k in ("group", "light", "red_light_run", "stop_needed", "blind_passed")]
        self.assertEqual(shown, ["signal_intersection", "red", "True", "True", "False"])


@unittest.skipUnless(find_spec("metadrive"), "needs the simulator packages")
class Planning(Scratch):
    def test_new_worlds_avoid_every_earlier_test(self):
        suites = {seed: benchmark.scenes_for(seed) for seed in (1, 2, 3)}
        self.assertEqual(len(suites[1]), 7 * 40 + 480)
        groups = Counter(benchmark.group_of(asdict(s)) for s in suites[1])
        self.assertEqual(groups, dict.fromkeys(LABELS, 40) | dict(pause=240, steady=80, standnear=80, standfar=80))
        self.assertGreaterEqual(min(s.seed for s in suites[1]), 20000)
        for name in benchmark.EARLIER:
            (self.root / name).parent.mkdir()
        used = [dict(seed=suites[1][0].seed)], [dict(seed=suites[2][-1].seed)]
        (self.root / "holdout/design.json").write_text(json.dumps(dict(scenes=used[0])))
        (self.root / "conditions/protocol.json").write_text(json.dumps(dict(blocks=[dict(variants=used[1])])))
        (self.root / "crossing-test/design.json").write_text(json.dumps(dict(scenes=[])))
        with mock.patch.object(benchmark.secrets, "randbits", side_effect=[1, 2, 3]):
            self.assertEqual(benchmark.new_worlds()[0], 3)

    def test_registration_checks_the_worlds_and_happens_once(self):
        from openpilot.tools.e2e_sim import validity

        checked = []
        small = [s for s in benchmark.scenes_for(5) if s.scenario_id.endswith("-000")]
        stubs = dict(new_worlds=lambda: (5, small), MODELS=dict(current=self.root / "m.pt", fixed=self.root / "m.pt"))
        (self.home / "design.json").unlink()
        with mock.patch.multiple(benchmark, **stubs), redirect_stdout(StringIO()):
            with mock.patch.object(validity, "check", side_effect=ValueError("blind")), self.assertRaisesRegex(ValueError, "blind"):
                benchmark.register()
            self.assertFalse((self.home / "design.json").exists())
            with mock.patch.object(validity, "check", side_effect=lambda specs: checked.extend(specs) or [dict(group="all")]):
                benchmark.register()
                with self.assertRaisesRegex(ValueError, "already registered"):
                    benchmark.register()
        plan, _ = benchmark.registered()
        self.assertEqual([s.scenario_id for s in checked], [f"test-{i}-000" for i in range(7)])
        self.assertEqual((plan["simulator"], plan["validity"]), (VERSION, [dict(group="all")]))
        self.assertEqual(plan["scenes"], [asdict(s) for s in small])
        self.assertLessEqual({"e2e_sim/openpilot_view.py", "e2e_sim/validity.py", "experiments/benchmark.py", "experiments/evaluate.py"}, set(plan["source"]))

    def test_shares_cover_everything_once_and_resume(self):
        from openpilot.tools.e2e_sim import policies, validity

        from experiments import evaluate, simulate, train, workers

        scenes = [s for s in benchmark.scenes_for(5) if s.scenario_id.endswith(("-000", "-001"))]
        self.save(dict(self.plan, scenes=[asdict(s) for s in scenes]))
        made = []

        def each(tasks, work, jobs, logs):
            for name, task in tasks:
                made.append(name)
                work(task)
            return []

        def run_case(policy, spec, arm, detector):
            self.assertEqual(policy, "stock" if arm == "openpilot" else "neural")
            return dict(arm=arm, luma_b64=""), []

        with (
            mock.patch.object(workers, "each", each), mock.patch.multiple(simulate, prepare=mock.DEFAULT, speed_up=lambda p: p),
            mock.patch.object(train, "load_policy", lambda _: "neural"), mock.patch.object(policies, "OpenpilotStockPolicy", lambda: "stock"),
            mock.patch.object(evaluate, "run_case", run_case), mock.patch.object(validity, "drive", lambda *_: dict(passed=False, arrived=False, collision=False, off_road=False, steps=760)),
            mock.patch.object(benchmark, "scenes_for", lambda _: scenes), redirect_stdout(StringIO()),
        ):
            benchmark.run(1, (0, 2))
            half = len(made)
            benchmark.run(1, (1, 2))
            self.assertEqual(sorted(made), sorted(f"{d}-{s['scenario_id']}" for d, s in benchmark.entries(dict(scenes=[asdict(s) for s in scenes]))))
            self.assertTrue(0 < half < len(made) == len(set(made)))
            blind = json.loads((self.home / "episodes/blind/test-5-000.json").read_text())["result"]
            self.assertEqual((blind["full_pass"], blind["timeout"]), (False, True))
            lost = self.home / "episodes/openpilot/test-0-000.json"
            lost.unlink()
            del made[:]
            benchmark.run(1, (0, 1))
            self.assertEqual(made, ["openpilot-test-0-000"])
            lost.write_text(json.dumps(dict(design="0")))
            with self.assertRaisesRegex(ValueError, "another design"):
                benchmark.run(1, (0, 1))
            old = dict(self.plan)
            del old["simulator"]
            self.save(old)
            with self.assertRaisesRegex(ValueError, "tag sim-v1.0.0"):
                benchmark.run(1, (0, 1))


if __name__ == "__main__":
    unittest.main()
