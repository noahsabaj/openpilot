"""A saved plan runs only on its own simulator, and stays checkable against its tag afterwards."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from openpilot.tools.e2e_sim import VERSION

from experiments.versions import check_source, digests, require_current, tagged

NAMES = ("e2e_sim/route.py", "e2e_sim/challenge.py", "e2e_planner/train_dagger.py", "experiments/evaluate.py")
CHALLENGE_1_0_0 = "46a226201368b62756ecb4bb3e6635712745fe8261d0175619a9f40fe20712e2"  # PROTOCOL.md


class Versions(unittest.TestCase):
    def test_an_old_plan_is_checked_against_its_tag(self):
        old = {name: tagged(name, "1.0.0") for name in NAMES}
        self.assertEqual(old["e2e_sim/challenge.py"], CHALLENGE_1_0_0)
        for plan in (dict(source=old), dict(simulator="1.0.0", source=old)):
            check_source(plan)
        with self.assertRaisesRegex(ValueError, "changed: e2e_sim/route.py$"):
            check_source(dict(source=old | {"e2e_sim/route.py": "0" * 64}))
        with self.assertRaisesRegex(ValueError, "sim-v0.0.1"):
            check_source(dict(simulator="0.0.1", source=old))

    def test_a_current_plan_is_checked_against_the_files_here(self):
        now = digests(NAMES)
        check_source(dict(simulator=VERSION, source=now))
        with self.assertRaisesRegex(ValueError, "e2e_sim/challenge.py"):
            check_source(dict(simulator=VERSION, source=now | {"e2e_sim/challenge.py": CHALLENGE_1_0_0}))

    def test_pinned_files_are_the_ones_that_run(self):
        """On a fleet machine experiments/ and e2e_planner/ are copies beside the checkout, not links into it."""
        from experiments import benchmark, versions

        for name in (*NAMES, *benchmark.SOURCES):
            self.assertTrue(versions._path(name).is_file(), name)
        with TemporaryDirectory() as folder:
            plan = dict(simulator=VERSION, source=digests(NAMES))
            copy = Path(folder) / "evaluate.py"
            copy.write_text("changed")
            with mock.patch.dict(versions.HERE, experiments=Path(folder)), self.assertRaisesRegex(ValueError, "experiments/evaluate.py"):
                check_source(plan)
        self.assertEqual(len(tagged("common/transformations/model.py", "1.0.0")), 64)

    def test_only_the_current_simulator_runs(self):
        require_current(dict(simulator=VERSION), "x")
        with self.assertRaisesRegex(ValueError, "holdout/design.json belongs to simulator 1.0.0 .* tag sim-v1.0.0"):
            require_current({}, str(Path("holdout/design.json")))


if __name__ == "__main__":
    unittest.main()
