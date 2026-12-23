"""Training-only experimental residual, kit safety, release audit and generated reports."""

import copy
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
from openpilot.tools.drive_lab import stage
from openpilot.tools.surround_lab import rig

from experiments import aggregate, audit_release, package, residual, sectors, summary, visual_replay

HOLDOUT = summary.R / "sim/holdout/results.json"
LEGACY = summary.R / "sim/legacy/results.json"
CROSSING = audit_release.ROOT / "crossing-test/results.json"


class Support(unittest.TestCase):
    def test_external_speeds_use_reference(self):
        v = np.array([0.0, 1.0, 3.0, 9.0, 15.0, 31.0])
        inputs = {"scarab_xy": np.ones((6, 5, 2), float)}
        for k in ("hidden", "feat_delta1s", "feat_delta2s", "parsed"):
            inputs[k] = np.zeros((6, 1))
        for mode in residual.KEYS:
            x = residual.matrix(inputs, v, mode)
            state = dict(
                mode=mode,
                lo=1.0,
                hi=9.0,
                mean=np.zeros(x.shape[1]),
                scale=np.ones(x.shape[1]),
                anchors=x[:2],
                coef=np.zeros((2, 10)),
                bias=np.full(10, 0.25),
            )
            result = residual.infer(inputs, v, state)
            np.testing.assert_array_equal(result[[0, 4, 5]], inputs["scarab_xy"][[0, 4, 5]])
            self.assertTrue(np.all(result[1:4] == 1.25))

    def test_development_outliers_do_not_recenter_features(self):
        x = np.arange(30).reshape(10, 3).astype(float)
        tr = np.arange(7)
        original = residual.embed(x, tr)
        x[7:] += 1.0e5
        changed = residual.embed(x, tr)
        np.testing.assert_array_equal(original[1], changed[1])
        np.testing.assert_array_equal(original[2], changed[2])

    def test_kit_refuses_paths_outside_allowlist(self):
        with tempfile.TemporaryDirectory() as d:
            file = Path(d) / "wrong.zip"
            with zipfile.ZipFile(file, "x") as z:
                z.writestr("KIT.json", json.dumps(dict(variant="training", schema=1, files={"../external": "a" * 64})))
                z.writestr("../external", b"a")
            with self.assertRaisesRegex(ValueError, "unexpected entry"):
                package.verify(file, package.checksum(file))
            with self.assertRaisesRegex(ValueError, "outer digest"):
                package.verify(file, "0" * 64)

    def test_no_recorded_logs_in_kit(self):
        names = [p.as_posix() for p in package.wanted(True)]
        self.assertEqual(len(names), len(set(names)))
        self.assertFalse(
            any("/raw/" in x or "forester" in x or x.endswith((".zst", ".rlog", ".hevc", ".jpg", ".jsonl")) for x in names)
        )

    def test_kits_from_before_the_crossing_study_still_verify(self):
        def kit(folder, listed, schema):
            file = Path(folder) / f"{len(list(Path(folder).iterdir()))}.zip"
            names = [p.as_posix() for p in package.wanted(True, listed)]
            with zipfile.ZipFile(file, "x") as z:
                files = {n: hashlib.sha256(n.encode()).hexdigest() for n in names}
                z.writestr("KIT.json", json.dumps(dict(variant="complete", schema=schema, files=files)))
                for n in names:
                    z.writestr(n, n)
            return package.verify(file, package.checksum(file))["files"]

        best = "experiments/run/crossing-models/c2.pt"
        with tempfile.TemporaryDirectory() as d:
            self.assertNotIn(best, kit(d, 1, 1))
            self.assertIn(best, kit(d, 2, 2))
            for listed, schema in ((1, 2), (2, 1)):
                with self.assertRaisesRegex(ValueError, "unexpected entry"):
                    kit(d, listed, schema)
            with self.assertRaisesRegex(ValueError, "invalid manifest"):
                kit(d, 2, 3)

    @unittest.skipUnless(CROSSING.is_file(), "local crossing study absent")
    def test_audit_covers_the_crossing_study(self):
        cohorts = audit_release.test_cohorts()
        self.assertEqual(cohorts["crossing_test"], 620)
        self.assertEqual(sum(cohorts[f"crossing_training_{i}"] for i in range(3)), 498)
        self.assertEqual(audit_release.verify_crossings()["episodes"], 1240)

        def altered(path):
            data = aggregate.read(path)
            if path.name == "results.json":
                data["groups"]["pause"]["fixed"]["collision"] += 1
            return data

        with patch.object(audit_release, "read", altered), self.assertRaisesRegex(ValueError, "totals differ"):
            audit_release.verify_crossings()

    @unittest.skipUnless(HOLDOUT.is_file() and LEGACY.is_file(), "local reports absent")
    def test_guide_sentences_follow_the_results(self):
        results, old = aggregate.read(HOLDOUT), aggregate.read(LEGACY)
        summary.check_narrative(results, old)

        def row(data, arm, case):
            return next(r for r in data["rows"][arm] if r["scenario_id"] == case)

        changes = (
            lambda new, _: new["overall"]["seven"].update(red_light_run=9),
            lambda new, _: new["overall"]["seven"].update(off_road=4),
            lambda new, _: row(new, "sim", "test-5-014").update(collision=True),
            lambda new, _: row(new, "front", "test-5-014").update(collision=False),
            lambda new, _: row(new, "seven", "test-3-000").update(timeout=False),
            lambda new, _: row(new, "seven", "test-2-006")["checks"].update(max_hold_ticks=9),
            lambda _, past: row(past, "seven", "H01").update(full_pass=False),
            lambda _, past: past["overall"]["seven"].update(full_pass=24),
        )
        for change in changes:
            new, past = copy.deepcopy(results), copy.deepcopy(old)
            change(new, past)
            with self.assertRaises(ValueError):
                summary.check_narrative(new, past)

    @unittest.skipUnless(HOLDOUT.is_file(), "local reports absent")
    def test_report_says_when_lights_and_cross_traffic_are_not_tested(self):
        report = aggregate.read(HOLDOUT)
        self.assertIn("passed 18 of 20 signal cases and 20 of 20 stop-sign cases", aggregate.markdown(report))
        self.assertNotIn("reference driver", aggregate.markdown(dict(report, design_sha256="0" * 64)))

    def test_one_definition_of_the_near_side_and_of_require(self):
        self.assertIs(visual_replay.near_side, sectors.near_side)
        inside = [(-8, 1.6), (2.5, -5.5), (0, 3)]
        outside = [(-8.1, 3), (2.6, 3), (0, 1.5), (0, -5.6)]
        self.assertTrue(all(sectors.near_side(*p) for p in inside))
        self.assertFalse(any(sectors.near_side(*p) for p in outside))
        self.assertIs(aggregate.require, rig.require)

    @unittest.skipUnless(Path("study/signals/receipt.json").is_file(), "sealed inputs absent")
    def test_receipts_are_saved_as_printed(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "seals.json"
            run = [sys.executable, "-B", "-m", "experiments.receipts", "--out", str(out)]
            printed = subprocess.run(run, check=True, capture_output=True, text=True).stdout
            self.assertEqual(out.read_text(), printed)
            self.assertEqual(sum(x["cases"] for x in json.loads(printed).values()), 125)

    def test_workspace_links_the_sealing_scripts(self):
        with tempfile.TemporaryDirectory() as d, patch("builtins.print"):
            root = Path(d).resolve()
            stage.materialize(root)
            for name in ("bench/lock.py", "study/lock.py", "study/signals/lock.py"):
                self.assertEqual((root / name).resolve(), stage.BASE / "study/lock.py")
            self.assertTrue(all((root / f"study/{n}.py").is_file() for n in ("ready", "label", "update", "signals/annotate")))
            stage.materialize(root, check=True)
            (root / "bench/lock.py").unlink()
            with self.assertRaisesRegex(ValueError, "bench/lock.py"):
                stage.materialize(root, check=True)


if __name__ == "__main__":
    unittest.main()
