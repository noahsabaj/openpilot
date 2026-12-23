"""Scoring of the recorded studies, the report bundle and the publisher, on synthetic data."""

import ast
import contextlib
import io
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from experiments.verify_reports import differences
from study import probe_train, suite
from web import pack_research, review

SOURCE = Path(__file__).resolve().parents[2]


def straight(speed):
    return np.column_stack([np.arange(1.0, 6.0) * speed, np.zeros(5)])


class NoActors:
    def overlaps(self, path, **kw):
        return False


class SuiteChecks(unittest.TestCase):
    def test_brake_to_a_stop(self):
        path = suite.brake(straight(10.0), 2.5)
        # v0^2 / 2a = 20 m, reached after 4 s
        np.testing.assert_allclose(path[:, 0], [8.75, 15.0, 18.75, 20.0, 20.0])
        np.testing.assert_allclose(path[:, 1], 0.0)

    def test_brake_to_a_floor_speed(self):
        path = suite.brake(straight(10.0), 2.0, floor=4.0)
        # 3 s of braking covers 21 m, then 4 m every second
        np.testing.assert_allclose(path[:, 0], [9.0, 16.0, 21.0, 25.0, 29.0])

    def test_brake_from_rest_and_never_past_the_path(self):
        np.testing.assert_array_equal(suite.brake(np.zeros((5, 2)), 1.5), np.zeros((5, 2)))
        path = straight(4.0)
        path[1:] = path[0]
        self.assertLessEqual(suite.brake(path, 0.5)[:, 0].max(), 4.0)

    def test_brake_follows_a_curve(self):
        turn = np.array([[4.0, 0.0], [8.0, 0.0], [8.0, 4.0], [8.0, 8.0], [8.0, 12.0]])
        path = suite.brake(turn, 0.8)
        # v0^2 / 2a = 10 m along the path: 8 m ahead, then 2 m to the right
        np.testing.assert_allclose(path[4], [8.0, 2.0])

    def test_stop_needs_stillness_and_place(self):
        truth = suite.brake(straight(10.0), 2.5)
        self.assertTrue(suite.score_path(truth, truth)["stop"])
        far = suite.score_path(truth * 1.3, truth)
        self.assertTrue(far["predicted_still"])
        self.assertFalse(far["stop"])
        self.assertAlmostEqual(far["end_dx_m"], 6.0)
        self.assertFalse(suite.score_path(straight(4.0), truth)["predicted_still"])

    def test_groups_and_tables(self):
        still, moving = np.zeros((5, 2)), straight(5.0)
        trajs = [
            dict(case="E01", panel="stop", subtype="red_light", observed=still.tolist()),
            dict(case="E02", panel="stop", observed=still.tolist()),
            dict(case="E03", panel="depart", observed=moving.tolist()),
        ]
        actors = {t["case"]: NoActors() for t in trajs}
        scores = suite.score(trajs, actors, lambda t: {"Still": still, "Moving": moving}, ("stop", "red_light", "depart", "conflict"))
        self.assertEqual(list(scores), ["stop", "red_light", "depart"])
        self.assertEqual([scores["stop"][m]["stop"] for m in ("Still", "Moving")], [2, 0])
        self.assertEqual(scores["red_light"]["Still"]["n"], 1)
        self.assertEqual([scores["depart"][m]["depart"] for m in ("Still", "Moving")], [0, 1])
        lines = suite.tables("E", scores)
        self.assertIn("### `E/stop` (`n=2`)", lines)
        row = "| Moving | 0.00 m | 0.00 m | 0.00 m | 0/1 | 0/1 | 1/1 | 1/1 | +0.00 m |"
        self.assertIn(row, lines)
        header, rule = lines[2:4]
        self.assertEqual({header.count("|"), rule.count("|"), row.count("|")}, {10})
        # Study C has no road-user labels, so its tables have no such columns.
        plain = suite.tables("C", suite.score(trajs, {}, lambda t: {"Still": still}, ("stop",)))
        self.assertEqual({plain[i].count("|") for i in (2, 3, 4)}, {8})

    def test_case_folders(self):
        self.assertEqual(suite.sealed("S08"), suite.ADV / "study/signals/task/sealed/S08.npy")
        self.assertEqual(suite.sealed("C04"), suite.ADV / "bench/task/sealed/C04.npy")


class ProbeChecks(unittest.TestCase):
    def test_policies_that_do_nothing_score_the_same(self):
        """A pooled and a moving-only probe can only be ranked when both are scored on the same clips."""
        regimes = ["stop", "cruise", "depart", "hold_still"]
        observed = np.array([suite.brake(straight(8.0), 2.0), straight(8.0), straight(2.0), np.zeros((5, 2))])
        scarab = np.array([straight(8.0), straight(8.0), np.zeros((5, 2)), np.zeros((5, 2))])
        quiet = np.zeros(4)
        masks = np.isin(regimes, ["stop"]), np.isin(regimes, ["cruise", "depart"])
        results = [
            probe_train.score_policy(dict(mode="fixed_1.5", moving_only=m, tau=0.5), quiet, quiet, scarab, observed, *masks)
            for m in (False, True)
        ]
        self.assertEqual(*results)
        self.assertEqual(results[0]["dev_false_stills"], 1)
        # Its calibration score on moving clips alone leaves out the false still, which is why the two cannot be compared.
        own = probe_train.calibrate_policy_on_dev(quiet[:2], quiet[:2], scarab[:2], observed[:2], regimes[:2], moving_only=True)
        self.assertGreater(own["score"], results[1]["score"])

    def test_labels_and_moving_rows(self):
        self.assertEqual(probe_train.stop_labels([dict(obs_last_step=1.0), dict(obs_last_step=1.1)]).tolist(), [1.0, 0.0])
        regimes = ["stop", "depart", "sig_move", "hold_still", "cruise"]
        self.assertEqual(probe_train.moving_rows(range(5), regimes).tolist(), [0, 2, 4])


class ReportChecks(unittest.TestCase):
    def test_differences(self):
        old = dict(a=[1.0, 2], b="x", elapsed_s=1.0)
        self.assertEqual(list(differences(dict(a=[1.0 + 1e-15, 2], b="x", elapsed_s=9.0), old, "r")), [])
        self.assertEqual(len(list(differences(dict(a=[1.001, 3], c="x", elapsed_s=1.0), old, "r"))), 4)
        self.assertEqual(len(list(differences(dict(old, a=[1.0]), old, "r"))), 1)

    def bundle(self, **reports):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for name, report in reports.items():
                path = root / "results" / (name.replace("__", "/").replace("_", "-") + ".json")
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(report))
            with patch.multiple(pack_research, D=root, R=root / "results"), contextlib.redirect_stdout(io.StringIO()):
                pack_research.main()
            return json.loads((root / "research.js").read_text().removeprefix("const RESEARCH = ").rstrip(";\n"))

    def test_half_a_section_survives_a_missing_report(self):
        closed = dict(overall=dict(n=25), by_family={})
        audit = dict(segments=2, gates={}, eps_envelope_active=None)
        out = self.bundle(sim__closed_loop_report=closed, forester__public_audit_report=audit, stop_root_cause={"x": 1})
        self.assertEqual(out["closedLoopSim"]["overall"], dict(n=25))
        self.assertIsNone(out["closedLoopSim"]["params"])
        self.assertEqual(len(out["closedLoopSim"]["videos"]), 1)
        self.assertIsNone(out["foresterSafety"]["longitudinal"])
        self.assertEqual(out["foresterSafety"]["audit"]["segments"], 2)
        self.assertEqual(out["stopAudit"], dict(hasStopRootCause=True, hasHeadsAudit=False, headsCases={}))
        self.assertEqual(len(out["reports"]), 3)
        self.assertNotIn("probe", out)

    def test_every_site_file_is_published(self):
        with TemporaryDirectory() as folder:
            source, target = Path(folder, "site"), Path(folder, "out")
            (source / "review").mkdir(parents=True)
            target.mkdir()
            for name in ("index.html", "surround.js", "Open Drive Lab.command", ".DS_Store"):
                (source / name).write_text("new")
            (target / "surround.js").write_text("old")
            review.publish_folder(source, target)
            self.assertEqual({p.name for p in target.iterdir()}, {"index.html", "surround.js", "Open Drive Lab.command"})
            self.assertEqual((target / "surround.js").read_text(), "new")

    def test_importing_a_script_does_no_work(self):
        names = [
            *("web/kit", "web/copy_base", "view/movie", "view/packdet", "bench/make_movies"),
            *("study/select_cases", "study/download_signals", "study/inputs", "study/signal_inputs"),
        ]
        for name in names:
            with self.subTest(name):
                for node in ast.parse((SOURCE / f"{name}.py").read_text()).body:
                    self.assertNotIsInstance(node, ast.For | ast.While | ast.With | ast.Assert)
                    calls = {ast.unparse(c.func).split(".")[-1] for c in ast.walk(node) if isinstance(c, ast.Call)}
                    if isinstance(node, ast.Assign | ast.Expr):
                        self.assertFalse(calls & {"open", "read_text", "write_text", "mkdir", "loads", "load", "pool"}, ast.unparse(node))


if __name__ == "__main__":
    unittest.main()
