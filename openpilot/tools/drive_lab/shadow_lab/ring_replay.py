"""Build a causal sidecar at the E shadow decision times without future actors or frames."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.feather as ft
from openpilot.tools.surround_lab.bev import evaluate_sidecar
from openpilot.tools.surround_lab.depth import MotionFilter, fuse, lift
from openpilot.tools.surround_lab.rig import load_rig, require
from scipy.spatial.transform import Rotation

from e2e_planner.causal import cached, check_source, checksum

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "../../outputs/Drive-Lab/results/shadow/past-ring.json"


def available(frame, anchor):
    """A nominally synchronized bundle can contain views acquired after the decision."""
    return {k: v for k, v in frame.items() if int(v["ns"]) <= anchor}


def replay(home, record, at, plan, speed):
    rig = load_rig(home / "rig.json")
    packets = json.loads((home / "boxes.json").read_text())["frames"]
    table = ft.read_table(
        record / "city_SE3_egovehicle.feather", columns=["timestamp_ns", "qx", "qy", "qz", "qw", "tx_m", "ty_m", "tz_m"]
    )
    ticks = table["timestamp_ns"].to_numpy()
    require(np.all(np.diff(ticks) > 0), "non-monotonic odometry")

    def pose(ns):
        i = int(np.searchsorted(ticks, ns, side="right") - 1)
        require(i >= 0 and 0 <= ns - ticks[i] <= 80_000_000, "absent host motion")
        q = np.array([table[k][i].as_py() for k in ("qx", "qy", "qz", "qw")])
        t = np.array([table[k][i].as_py() for k in ("tx_m", "ty_m", "tz_m")])
        return Rotation.from_quat(q).as_matrix(), t

    tracker = MotionFilter()
    used = Counter()
    late = 0
    last = None
    for group in packets:
        frame = available(group["cameras"], at)
        late += len(group["cameras"]) - len(frame)
        if not frame:
            continue
        ns = max(v["ns"] for v in frame.values())
        require(0 <= at - ns <= 2_100_000_000, "clock outside window")
        used.update(frame.keys())
        tracks = tracker.step(ns, fuse(lift(rig, frame, ground_z=-0.34)), pose(ns))
        last = ns
    require(last is not None and at - last < 150_000_000 and len(used) == 7, "incomplete tracking window")
    if last < at:
        tracks = tracker.step(at, None, pose(at))
    # Dataset plans use positive right. The camera rig uses positive left.
    plan = np.asarray(plan, dtype=float) * np.array([1.0, -1.0])
    qualified = [v for v in tracks if v.confirmed and v.sigma_m <= 2.5 and v.confidence >= 0.45 and v.age_s <= 0.3]
    alerts = evaluate_sidecar(qualified, plan_xy=plan, ego_vx_mps=float(speed))
    lookup = {t.track_id: t for t in qualified}
    for x in alerts:
        tr = lookup[x["track_id"]]
        x.update(sigma_m=round(tr.sigma_m, 3), age_s=round(tr.age_s, 4), visibility=tr.visibility)
        if x["kind"] == "rear_approach":
            x["ttc_s"] = round(abs(tr.x) / x["closing_vx_mps"], 3)
    return dict(
        used=dict(used),
        excluded_late=late,
        latest_age_ms=(at - last) * 1e-6,
        confirmed=sum(v.confirmed for v in tracks),
        qualified=len(qualified),
        alerts=alerts,
    )


def build():
    study = ROOT / "study"
    ref = json.loads((study / "task/sealed/index.json").read_text())
    choices = json.loads((study / "selection.json").read_text())
    features = study / "probe/test_features.npz"
    rows = json.loads((study / "probe/test_meta.json").read_text())["cases"]
    plans = np.load(features, allow_pickle=False)["scarab_xy"]
    v = cached("test")
    result = {}
    for i, meta in enumerate(rows):
        cid = meta["case"]
        home = study / "conflict_rings" / cid
        if not (home / "boxes.json").is_file():
            continue
        frames = json.loads((home / "frames.json").read_text())
        require(frames["record"] == choices[cid]["record"] and ref[cid]["stamp"] == frames["anchor_ns"], "anchor mismatch")
        result[cid] = replay(home, check_source(study / "raw", frames["record"]), frames["anchor_ns"], plans[i], v[i])
    require(len(result) == 20, "expected 20 available windows")
    payload = {
        "schema": "ring-before-decision-v1",
        "cases": result,
        "n": len(result),
        "feature_hash": checksum(features),
        "excluded_after_decision": sum(r["excluded_late"] for r in result.values()),
        "available": sum(sum(r["used"].values()) for r in result.values()),
    }
    OUT.parent.mkdir(exist_ok=True, parents=True)
    OUT.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    print("Replay", payload["n"], "clips", payload["available"], "used", payload["excluded_after_decision"], "late")


if __name__ == "__main__":
    build()
