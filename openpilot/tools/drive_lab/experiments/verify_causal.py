"""Counterfactual input audit: perturb only future targets in memory, rerun actual shadow inference."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from e2e_planner import causal
from shadow_lab import shadow_logger as logger


def replay(folder, labels, name):
    original = np.load
    filename = logger.PROBE_V1 / "test_features.npz"
    out = folder / (name + ".jsonl")

    def source(path, *args, **options):
        if path == filename:
            with original(filename, allow_pickle=False) as z:
                return {key: labels if key == "obs_xy" else z[key] for key in z.files}
        return original(path, *args, **options)

    with patch.object(np, "load", source), patch.object(sys, "argv", ["shadow", "--out", str(out)]):
        logger.main()
    return [json.loads(x) for x in out.read_text().splitlines()]


def verify():
    home = Path("study")
    train = json.loads((home / "probe_v2/train_v2_meta.json").read_text())["clips"]
    test = json.loads((home / "probe/test_meta.json").read_text())["cases"]
    np.testing.assert_array_equal(causal.train_speed(train), causal.cached("train"))
    np.testing.assert_array_equal(causal.test_speed(test), causal.cached("test"))
    with np.load(logger.PROBE_V1 / "test_features.npz", allow_pickle=False) as data:
        a = np.zeros_like(data["obs_xy"])
    b = a.copy()
    b[:, :, 0] = np.arange(1, 6) * 55.0
    with TemporaryDirectory() as folder:
        still = replay(Path(folder), a, "still")
        rapid = replay(Path(folder), b, "moving")

    def predicted(x):
        return {k: v for k, v in x.items() if not k.startswith("posthoc_")}

    output = json.loads((logger.CONFLICT_BEV).read_text())
    same = sum(predicted(x) == predicted(y) for x, y in zip(still, rapid, strict=True))
    changed = sum(x["posthoc_obs_stopped"] != y["posthoc_obs_stopped"] for x, y in zip(still, rapid, strict=True))
    if same != 93 or changed != 93:
        raise ValueError("future-target negative control failed")
    result = dict(
        verified_training_speeds=len(train),
        verified_test_speeds=len(test),
        unchanged_decisions=same,
        flipped_outcomes=changed,
        method=causal.METHOD,
        checkpoint=causal.checksum(logger.DEFAULT_CKPT),
        ring_views_used=output["available"],
        ring_views_after_decision_rejected=output["excluded_after_decision"],
        explanation="Replaced all future positions in memory with two alternatives, stationary and moving 55 m per second. "
        "Each prediction, priority score and disagreement flag must remain unchanged. Outcome labels must flip.",
    )
    target = logger.DEFAULT_OUT.parent / "causal-verification.json"
    target.write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    verify()
