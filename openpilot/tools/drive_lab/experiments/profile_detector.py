"""Compare CPU thread counts on identical recorded simulation mosaics. No trial or score changes."""

import json
import time
from pathlib import Path

import cv2
import numpy as np
from openpilot.tools.surround_lab.detector import Detector, decode, input_image


def compare():
    cv2.setNumThreads(1)
    home = Path("experiments/run")
    paths = [p for key in ("K00", "dev-5-000", "dev-6-000", "H01") for p in sorted(home.glob(key + "_*.jpg"))[::3]]
    if not paths:
        raise ValueError("expected local development mosaics")
    feeds = [input_image(cv2.imread(str(p)))[0] for p in paths]
    networks = {t: Detector(Path("view/detection/yolox_s.onnx"), t) for t in (1, 2, 3)}
    rows = {t: [] for t in networks}
    maximum = {t: 0.0 for t in networks}
    equal = {t: 0 for t in networks}
    for net in networks.values():
        net.model.run(["output"], {"images": feeds[0]})
    for i, x in enumerate(feeds):
        preds = {}
        for th in np.roll(np.array([3, 1, 2]), i % 3):
            model = networks[th].model
            t = time.monotonic()
            preds[th] = model.run(["output"], {"images": x})[0]
            rows[th].append((time.monotonic() - t) * 1000)
        refs = decode(preds[3], 1.0, 640, 640, 0.28)
        for th, values in preds.items():
            maximum[th] = max(maximum[th], float(abs(values - preds[3]).max()))
            equal[th] += int(refs == decode(values, 1.0, 640, 640, 0.28))
    by_threads = {
        t: dict(
            median_ms=round(float(np.median(lat)), 2),
            mean_ms=round(float(np.mean(lat)), 2),
            p95_ms=round(float(np.percentile(lat, 95)), 2),
            max_tensor_difference=maximum[t],
            identical_decoded=equal[t],
            cases=len(lat),
        )
        for t, lat in rows.items()
    }
    (home / "thread-profile.json").write_text(json.dumps(by_threads, indent=2) + "\n")
    print(by_threads)


if __name__ == "__main__":
    compare()
