"""The stop threshold, the disagreement flag and the review ranking of the shadow replay."""

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from e2e_planner.causal import cached, checksum
from e2e_planner.model import E2EUrbanPlanner
from e2e_planner.train_offline import calibrate_continuous_dev
from experiments.forecast_audit import OUT_DIR, outputs
from shadow_lab import shadow_logger as logger

HAVE_DATA = logger.DEFAULT_CKPT.is_file() and (logger.PROBE_V2 / "train_v2.npz").is_file() and logger.CONFLICT_BEV.is_file()


class ShadowChecks(unittest.TestCase):
    def test_two_models_holding_a_stopped_car_agree(self):
        flag = logger.brake_disagreement
        self.assertFalse(flag(0.9, 0.58, 0.2, 0.1))
        self.assertTrue(flag(0.001, 0.58, 0.2, 0.1))
        self.assertTrue(flag(0.9, 0.58, 8.0, 6.0))
        self.assertFalse(flag(0.9, 0.58, 0.2, 6.0))
        self.assertFalse(flag(0.5, 0.58, 8.0, 6.0))

    def test_other_checkpoints_keep_their_own_threshold(self):
        with TemporaryDirectory() as folder:
            path = Path(folder, "other.pt")
            path.write_bytes(b"other")
            self.assertEqual(logger.stop_threshold(path, dict(tau=0.4)), 0.4)

    @unittest.skipUnless(HAVE_DATA, "local checkpoint and recorded features absent")
    def test_threshold_is_calibrated_on_the_single_network(self):
        torch.set_num_threads(1)
        ck = torch.load(logger.DEFAULT_CKPT, map_location="cpu", weights_only=True)
        net = E2EUrbanPlanner()
        net.load_state_dict(ck["state_dict"])
        dev = np.array(json.loads((OUT_DIR / "e2e-offline-report.json").read_text())["split"]["dev_rows"])
        clips = json.loads((logger.PROBE_V2 / "train_v2_meta.json").read_text())["clips"]
        names = dict(sig_stop="stop", sig_move="cruise")
        regimes = [names.get(clips[i]["regime"], clips[i]["regime"]) for i in dev]
        with np.load(logger.PROBE_V2 / "train_v2.npz", allow_pickle=False) as train:
            rgb = {k: train[k][dev] for k in ("rgb_narrow", "rgb_upper")}
            hidden = torch.from_numpy(train["hidden"][dev].astype(np.float32)).sub(ck["sc_mean"]).div(ck["sc_std"]).float()
            scarab, observed = train["scarab_xy"][dev].astype(np.float64), train["obs_xy"][dev].astype(np.float64)
        _, p_stop, decel = outputs([net.eval()], rgb, hidden, cached("train")[dev])
        policy = calibrate_continuous_dev(p_stop, decel, scarab, observed, regimes)
        self.assertEqual(policy["tau"], logger.SINGLE_SEED_TAU[checksum(logger.DEFAULT_CKPT)])
        self.assertNotEqual(policy["tau"], ck["dev_policy"]["tau"])

    @unittest.skipUnless(HAVE_DATA, "local checkpoint and recorded features absent")
    def test_camera_coverage_does_not_change_the_ranking(self):
        def replay(out):
            with patch.object(sys, "argv", ["shadow", "--out", str(out)]):
                logger.main()
            return [json.loads(line) for line in out.read_text().splitlines()]

        with TemporaryDirectory() as folder:
            covered = replay(Path(folder, "a.jsonl"))
            with patch.object(logger, "_load_bev_alerts", dict):
                blind = replay(Path(folder, "b.jsonl"))
        self.assertEqual([e["divergence_score"] for e in covered], [e["divergence_score"] for e in blind])
        self.assertTrue(any(e["bev_alert_count"] for e in covered))
        for e in blind:
            self.assertEqual((e["bev_available"], e["bev_alert_count"], e["bev_min_ttc_s"], e["bev_alert_kinds"]), (False, None, None, []))


if __name__ == "__main__":
    unittest.main()
