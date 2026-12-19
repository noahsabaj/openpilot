"""Checks for causal clock selection and the unavailable future."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from e2e_planner import causal
from shadow_lab.ring_replay import available


class PastMotion(unittest.TestCase):
    def test_motion_independent_of_future(self):
        times = np.arange(-12, 21) * 0.05
        xy = np.c_[times * 3.0, times * 4.0]
        self.assertAlmostEqual(causal.past_speed(times, xy, 0), 5.0)
        xy[times > 0] = np.nan
        self.assertAlmostEqual(causal.past_speed(times, xy, 0), 5.0)
        xy[times > 0] = 1.0e6
        self.assertAlmostEqual(causal.past_speed(times, xy, 0), 5.0)

    def test_missing_duplicated_stale_and_invalid_samples(self):
        ticks = np.arange(-20, 1) * 0.05
        xy = np.zeros((len(ticks), 2))
        with self.assertRaises(ValueError):
            causal.past_speed(ticks, xy, 0.12)
        for when in (ticks[:-6].tolist() + ticks[-5:].tolist(), np.r_[ticks, ticks[-1]], ticks[::-1]):
            with self.assertRaises(ValueError):
                causal.past_speed(when, np.zeros((len(when), 2)), 0.0)
        xy[-3] = np.nan
        with self.assertRaises(ValueError):
            causal.past_speed(ticks, xy, 0.0)

    def test_missing_and_invalid_camera_support(self):
        packets = {"FRONT": {"ns": 1000}, "LEFT": {"ns": 995}, "RIGHT": {"ns": 1001}}
        self.assertEqual(set(available(packets, 1000)), {"FRONT", "LEFT"})
        self.assertEqual(available(packets, 994), {})

    def test_recording_paths_do_not_escape(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            with self.assertRaises(ValueError):
                causal.check_source(root, "../")
            with self.assertRaises(ValueError):
                causal.check_source(root, "absent")
            with self.assertRaises(ValueError):
                causal.train_speed([{"record": "train/a"}, {"record": "train/a"}], root)

    def test_cached_motion_requires_matching_order_and_bytes(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            home = root / "study/probe_v2"
            home.mkdir(parents=True)
            a = home / "train_v2_meta.json"
            b = root / "study/probe/test_meta.json"
            b.parent.mkdir()
            a.write_text("one")
            b.write_text("two")
            target = home / "motion_past.npz"
            np.savez(target, train=np.array([2.1]), test=np.array([3.2]))
            (home / "motion_past.json").write_text(
                json.dumps(
                    dict(
                        method=causal.METHOD,
                        train_n=1,
                        test_n=1,
                        cache_sha256=causal.checksum(target),
                        train_input_sha256=causal.checksum(a),
                        test_input_sha256=causal.checksum(b),
                    )
                )
            )
            self.assertEqual(causal.cached("train", root)[0], 2.1)
            b.write_text("different")
            with self.assertRaises(ValueError):
                causal.cached("test", root)
            b.write_text("two")
            target.write_bytes(b"different")
            with self.assertRaises(ValueError):
                causal.cached("train", root)


if __name__ == "__main__":
    unittest.main()
