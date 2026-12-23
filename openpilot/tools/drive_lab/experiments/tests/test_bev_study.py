"""Checks for the E/conflict camera study, the BEV governor and the AV2 downloads."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
from xml.etree import ElementTree as ET

import numpy as np
import pyarrow as pa
import pyarrow.feather as ft
import requests
from openpilot.tools.surround_lab.av2 import AV2_GROUND_Z
from openpilot.tools.surround_lab.av2_score import LAYOUTS
from openpilot.tools.surround_lab.bev import EgoTrack
from openpilot.tools.surround_lab.rig import View

from experiments import depth_bench
from study import conflict_bev, data
from study.bev_governor import apply_bev_governor
from view import av_download

PLAN = np.column_stack([np.arange(1.0, 6.0) * 10.0, np.zeros(5)])
JPEG = b"\xff\xd8 image"
KEY = "val/0-a/sensors/cameras/ring_front_center/1.jpg"


def stopped(key, x, hits):
    return EgoTrack(key, "vehicle", x, 0.0, 0.0, 0.0, x, 0.0, 0.9, hits, 0, True, (View.FRONT,))


def response(content):
    return SimpleNamespace(content=content, raise_for_status=lambda: None)


def listed(truncated="false"):
    return response(f"<R><IsTruncated>{truncated}</IsTruncated><Key>{av_download.PREFIX}a.jpg</Key></R>".encode())


class Study(unittest.TestCase):
    def test_road_height_equals_the_locked_benchmark(self):
        self.assertEqual(AV2_GROUND_Z, depth_bench.AV2_GROUND_Z)

    def test_weak_track_does_not_hide_a_confirmed_one(self):
        alone, risk = apply_bev_governor(PLAN, [stopped(1, 25.0, 12)])
        np.testing.assert_allclose(alone[:, 0], [9.6, 18.5, 26.6, 34.0, 40.6], atol=0.06)
        both, acted = apply_bev_governor(PLAN, [stopped(1, 25.0, 12), stopped(2, 20.0, 2)])
        np.testing.assert_array_equal(both, alone)
        self.assertEqual((risk["track_id"], acted["track_id"]), (1, 1))
        path, acted = apply_bev_governor(PLAN, [stopped(2, 20.0, 2)])
        np.testing.assert_array_equal(path, PLAN)
        self.assertIsNone(acted)

    def test_pooled_error_weighs_every_match(self):
        errors = {"a": [1.0], "b": [3.0, 3.0, 3.0]}
        row = lambda e: dict(
            gt_observations=5,
            matched_observations=len(e),
            median_loc_error_m=float(np.median(e)),
            conflict_sweeps_present=1,
            conflict_sweeps_matched=0,
            window_alert_counts={},
            window_non_forward_alerts=0,
        )
        cases = [{"layouts": dict.fromkeys(LAYOUTS, row(e))} for e in errors.values()]
        pooled = conflict_bev.pool_cases(cases, dict.fromkeys(LAYOUTS, sum(errors.values(), [])))
        self.assertEqual({(p["recall"], p["median_loc_error_m"]) for p in pooled.values()}, {(0.4, 3.0)})

    def test_conflict_start_is_seen_from_the_starting_pose(self):
        # The car drives at 10 m/s toward one stopped 24 m ahead of its position at the decision, 3 s in.
        ticks = np.arange(0, 9_000_000_001, 50_000_000)
        turn = {"qx": 0.0, "qy": 0.0, "qz": 0.0, "qw": 1.0, "ty_m": 0.0, "tz_m": 0.0}
        poses = [{**turn, "timestamp_ns": int(t), "tx_m": t * 1e-8} for t in ticks]
        size = {"length_m": 4.0, "width_m": 2.0, "height_m": 1.5, "num_interior_pts": 50}
        actor = {**turn, **size, "category": "REGULAR_VEHICLE", "track_uuid": "stopped"}
        labels = [{**actor, "timestamp_ns": int(t), "tx_m": 54.0 - t * 1e-8} for t in ticks[::2]]
        plan = {"clear_and_progress": True}
        row = {"forecasts": dict.fromkeys(("Scarab", "Springbok"), PLAN), "diagnostics": dict.fromkeys(("Scarab", "Springbok"), plan)}
        cam = {
            "role": "FRONT",
            "width": 64,
            "height": 48,
            "K": [[23.0, 0.0, 32.0], [0.0, 23.0, 24.0], [0.0, 0.0, 1.0]],
            "vehicle_from_camera": [[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]],
            "center": [0.0, 0.0, 1.3],
        }
        with TemporaryDirectory() as root, patch.object(conflict_bev, "RAW", Path(root)):
            root = Path(root)
            ft.write_feather(pa.Table.from_pylist(poses), root / "city_SE3_egovehicle.feather")
            # The end of the window is written first, so the order in the file cannot stand in for time.
            ft.write_feather(pa.Table.from_pylist(labels[::-1]), root / "annotations.feather")
            (root / "rig.json").write_text(json.dumps({"coordinate_system": "forward-left-up", "time_unit": "ns", "cameras": [cam]}))
            frame = {"rel_s": 0.0, "ref_ns": 3_000_000_000, "cameras": {"FRONT": {"ns": 3_000_000_000, "detections": []}}}
            case, errors = conflict_bev.evaluate_case("X", "", 3_000_000_000, root / "rig.json", {"frames": [frame]}, row)
        (seen,) = case["conflict_actors"]
        self.assertEqual((seen["range_start_m"], seen["range_t0_m"]), (44.0, 24.0))
        self.assertEqual(errors, {k: [] for k in LAYOUTS})


class Downloads(unittest.TestCase):
    def test_obtain_retries_a_bad_image_and_keeps_only_a_whole_one(self):
        replies = iter([response(b"<Error/>"), response(JPEG)])
        with TemporaryDirectory() as root, patch.object(data.time, "sleep"):
            path = data.obtain(KEY, root=Path(root), get=lambda url, timeout: next(replies))
            self.assertEqual((path, path.read_bytes()), (Path(root) / KEY, JPEG))
            self.assertEqual([p.name for p in path.parent.iterdir()], ["1.jpg"])
            with self.assertRaises(ValueError):
                data.obtain("../outside.jpg", root=Path(root))

    def test_listing_retries_a_cut_off_body(self):
        body = f"<R><IsTruncated>false</IsTruncated><Key>{data.TOP}val/x</Key></R>".encode()
        with patch.object(data.time, "sleep"), patch.object(data.requests, "get", side_effect=[response(body[:-9]), response(body)]):
            self.assertEqual(data.listing("val/"), ["val/x"])
        with patch.object(data.time, "sleep"), patch.object(data.requests, "get", return_value=response(b"<R>")):
            self.assertRaises(ET.ParseError, data.listing, "val/")

    def test_viewer_download_survives_an_interrupted_write(self):
        def cut_off(path, content):
            with open(path, "wb") as f:
                f.write(content[:3])
            raise OSError("disk full")

        with TemporaryDirectory() as root, patch.object(av_download, "Path", lambda p: Path(root) / p):
            with patch.object(requests, "get", return_value=response(JPEG)):
                with patch.object(Path, "write_bytes", cut_off), self.assertRaises(OSError):
                    av_download.get("a.jpg")
                av_download.get("a.jpg")
            self.assertEqual((Path(root) / "av2/a.jpg").read_bytes(), JPEG)

    def test_viewer_listing_refuses_a_partial_page(self):
        with patch.object(requests, "get", return_value=listed()):
            self.assertEqual(av_download.keys(""), ["a.jpg"])
        with patch.object(requests, "get", return_value=listed("true")), self.assertRaises(AssertionError):
            av_download.keys("")


if __name__ == "__main__":
    unittest.main()
