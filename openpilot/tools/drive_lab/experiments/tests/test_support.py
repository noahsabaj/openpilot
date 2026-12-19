"""Training-only experimental residual, kit safety and statistical pairing."""

import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

from experiments import package, residual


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


if __name__ == "__main__":
    unittest.main()
