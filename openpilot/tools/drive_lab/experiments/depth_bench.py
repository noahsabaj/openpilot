"""Score RGB depth against AV2 labels, with odometry-only gaps and paired log resampling.

Run from the research workspace. AV2 © Argo AI LLC, CC BY-NC-SA 4.0.
Camera images and annotation files stay local. Ground truth is used only for scoring.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from openpilot.tools.surround_lab import depth
from openpilot.tools.surround_lab.av2_score import FRONT, RING, sweeps
from openpilot.tools.surround_lab.bev import (
    DEFAULT_MATCH_RADIUS,
    _match_points,
    fuse_detections,
    lift_frame,
)
from openpilot.tools.surround_lab.detector import YOLOX_S_SHA256
from openpilot.tools.surround_lab.rig import load_rig, require

from e2e_planner.causal import checksum

# Estimated from vehicle bottoms on the development logs, with no per-frame adaptation.
AV2_GROUND_Z = -0.34


@dataclass
class Scores:
    truth: int = 0
    estimates: int = 0
    loss: list = field(default_factory=list)
    coverage: list = field(default_factory=list)
    sigma: list = field(default_factory=list)
    ids: dict = field(default_factory=dict)
    switches: int = 0
    reused: int = 0
    seen: int = 0
    coast: int = 0
    coast_matched: int = 0
    occluded: int = 0

    def add(self, key, truth, estimates):
        self.truth += len(truth)
        self.estimates += len(estimates)
        self.seen += 1
        for pred in estimates:
            self.coast += getattr(pred, "age_s", 0) > 0
            self.occluded += getattr(pred, "visibility", None) == "occluded"
        for tag, gate in DEFAULT_MATCH_RADIUS.items():
            items = [(u, pos) for u, label, pos in truth if tag == label]
            objects = [o for o in estimates if o.tag == tag]
            points = np.asarray([pos for _, pos in items])
            coords = np.asarray([[o.x, o.y] for o in objects])
            for i, j, d in _match_points(points, coords, gate):
                self.loss.append(d)
                pred = objects[j]
                if getattr(pred, "age_s", 0) > 0:
                    self.coast_matched += 1
                if hasattr(pred, "track_id"):
                    track = (key, items[i][0])
                    prior = self.ids.get(track)
                    if prior and self.seen - prior[0] == 1:
                        self.reused += 1
                        self.switches += prior[1] != pred.track_id
                    self.ids[track] = (self.seen, pred.track_id)
                if getattr(pred, "sigma_m", None) is not None:
                    self.sigma.append(pred.sigma_m)
                    self.coverage.append(d <= 2 * pred.sigma_m)

    def report(self):
        def pct(n, d):
            return None if not d else round(100 * n / d, 3)

        def quantile(items, p):
            return round(float(np.quantile(items, p)), 3) if items else None

        return dict(
            observations=self.truth,
            estimates=self.estimates,
            matched=len(self.loss),
            recall_pct=pct(len(self.loss), self.truth),
            matched_predictions_pct=pct(len(self.loss), self.estimates),
            median_m=quantile(self.loss, 0.5),
            p90_m=quantile(self.loss, 0.9),
            matched_median_sigma_m=quantile(self.sigma, 0.5),
            matched_within_2sigma_pct=pct(sum(self.coverage), len(self.coverage)),
            consecutive_pairs=self.reused,
            id_switches=self.switches,
            coasted=self.coast,
            coast_matched=self.coast_matched,
            occluded=self.occluded,
        )


def read(path):
    return json.loads(Path(path).read_text())


def layout(split, mode):
    base = Path("study")
    if mode == "continuous" and split == "dev":
        home = base / "conflict_rings"
        folders = sorted(home.glob("*/frames.json"))
        return home, home, {p.parent.name: read(p)["record"] for p in folders}
    suffix = ("" if split == "dev" else "_extra") if mode == "sparse" else "_continuous"
    home = base / ("rings" + suffix)
    boxes = base / ("ring" + suffix + "_results")
    return home, boxes, {k: x["record"] for k, x in read(home / "sample.json").items()}


def validate_splits():
    a, b = (set(layout("test", mode)[2].values()) for mode in ("sparse", "continuous"))
    require(a == b and len(a) == 20, "missing or repeated test recordings")
    seen = set(layout("dev", "sparse")[2].values()) | set(layout("dev", "continuous")[2].values())
    for f in ("study/selection.json", "study/signals/selection.json"):
        seen |= {x["record"] for x in read(f).values()}
    seen |= {x["record"] for x in read("study/probe_v2/train_v2_meta.json")["clips"]}
    require(not a & seen and not any("02678d04-cc9f-3148-9f95-1ba66347dff9" in x for x in a), "recordings overlap")


def score(split, mode):
    home, det_root, roster = layout(split, mode)
    total = defaultdict(Scores)
    logs = {}
    max_age = max_skew = max_annotation_skew = 0
    counts = Counter()
    signature = hashlib.sha256()
    for key, rec in sorted(roster.items()):
        raw = Path("study/raw").resolve()
        folder = (raw / rec).resolve()
        require(folder.is_relative_to(raw), "bad record")
        rig = home / key / "rig.json"
        boxes = det_root / key / "boxes.json"
        cams = load_rig(rig)
        corrected = {r: replace(cam, center=cam.center - np.array([0.0, 0.0, AV2_GROUND_Z])) for r, cam in cams.items()}
        require(set(cams) == RING, "incomplete rig")
        payload = read(boxes)
        if split == "test":
            require(payload["sha256"] == YOLOX_S_SHA256, "detector version changed")
            require(len(payload["frames"]) == {"continuous": 25, "sparse": 6}[mode], "lost exposure")
        for path in (rig, boxes, folder / "annotations.feather", folder / "city_SE3_egovehicle.feather"):
            signature.update(checksum(path).encode())
        poses, ref = sweeps(folder)
        stamps = np.asarray(sorted(poses))
        gt_stamps = np.asarray(sorted(ref))
        group = defaultdict(Scores)
        tracker = depth.MotionFilter()
        dropout = depth.MotionFilter()
        prev = None
        for fi, entry in enumerate(payload["frames"]):
            frame = entry.get("cameras", entry)
            require(set(frame) == {x.name for x in RING}, "incomplete frame")
            ts = int(frame["FRONT"]["ns"])
            # Only consume a frame group after the latest included exposure.
            ns = max(int(v["ns"]) for v in frame.values())
            skew = ns - min(int(v["ns"]) for v in frame.values())
            require(skew <= 55_000_000 and (prev is None or ns > prev), "unaligned camera frames")
            prev = ns
            max_skew = max(skew, max_skew)
            i = int(np.searchsorted(stamps, ns, side="right") - 1)
            require(i >= 0 and ns - int(stamps[i]) <= 80_000_000, "stale host pose")
            max_age = max(max_age, ns - int(stamps[i]))
            pose = poses[int(stamps[i])]
            measured = depth.lift(cams, frame, ground_z=AV2_GROUND_Z)
            current = depth.fuse(measured)
            result = {
                "corrected_plane": fuse_detections(lift_frame(corrected, frame)),
                "flat": fuse_detections(lift_frame(cams, frame)),
                "depth": current,
                "forward_depth": depth.fuse([m for m in measured if m.roles[0] in FRONT]),
            }
            if mode == "continuous":
                result["tracked"] = tracker.step(ns, current, pose)
                result["confirmed"] = [v for v in result["tracked"] if v.confirmed]
                result["quality"] = [
                    v for v in result["confirmed"] if v.sigma_m <= 2.5 and v.confidence >= 0.45 and 3.0 <= v.range_m <= 35.0
                ]
                missing = fi in (8, 9, 10, 16, 17, 18)
                result["blackout"] = dropout.step(ns, [] if missing else current, pose)
                if missing:
                    result["gap_only"] = result["blackout"]
                    result["intact_on_gap"] = result["tracked"]
            # No object labels enter any of the prediction functions above.
            nearest = int(gt_stamps[np.argmin(abs(ts - gt_stamps))])
            if abs(nearest - ts) > (55_000_000 if mode == "continuous" and split == "dev" else 26_000_000):
                counts["unaligned"] += 1
                if split == "test":
                    raise ValueError("unaligned test annotations")
                continue
            max_annotation_skew = max(max_annotation_skew, abs(nearest - ns))
            counts["sweeps"] += 1
            r, t = pose if mode == "continuous" else poses[nearest]
            truth = [(u, tag, (r.T @ (v[-1] - t))[:2]) for u, (tag, v) in ref[nearest].items()]
            for name, preds in result.items():
                total[name].add(key, truth, preds)
                group[name].add(key, truth, preds)
                if name in ("flat", "depth", "tracked"):
                    for tag in ("person", "vehicle"):
                        total[name + "_" + tag].add(
                            key, [item for item in truth if item[1] == tag], [p for p in preds if p.tag == tag]
                        )
        require(bool(group), "no aligned labels for " + key)
        logs[key] = {k: s.report() for k, s in group.items()}
    pairs = {}
    sampled = np.random.default_rng(554322).integers(len(logs), size=(10000, len(logs)))
    compare = [("depth", "flat"), ("depth", "corrected_plane"), ("depth", "forward_depth")]
    if mode == "continuous":
        compare.extend([("tracked", "depth"), ("blackout", "tracked"), ("gap_only", "intact_on_gap")])
    for a, b in compare:
        delta = np.array([[x[a]["matched"] - x[b]["matched"], x[a]["observations"]] for x in logs.values()])
        draws = delta[sampled].sum(axis=1)
        draws = draws[draws[:, 1] > 0]
        pairs[a + "_minus_" + b] = dict(
            delta_recall_pp=round(float(100 * delta[:, 0].sum() / delta[:, 1].sum()), 3),
            paired_record_95pp=np.quantile(100 * draws[:, 0] / draws[:, 1], [0.025, 0.975]).round(3).tolist(),
        )
    return dict(
        split=split,
        mode=mode,
        logs=len(logs),
        inputs_sha256=signature.hexdigest(),
        counts=dict(counts),
        max_host_pose_age_ms=max_age * 1e-6,
        max_camera_skew_ms=max_skew * 1e-6,
        max_annotation_skew_ms=max_annotation_skew * 1.0e-6,
        by_log=logs,
        metrics={k: v.report() for k, v in total.items()},
        paired=pairs,
    )


def version():
    root = Path(depth.__file__).parent
    return {
        p.name: checksum(p)
        for p in [root / k for k in ("depth.py", "bev.py", "rig.py", "av2_score.py", "detector.py")] + [Path(__file__)]
    }


def main():
    arg = argparse.ArgumentParser()
    arg.add_argument("action", choices=["dev", "freeze", "test"])
    arg.add_argument("--folder", type=Path, default=Path("experiments/run/depth"))
    opts = arg.parse_args()
    opts.folder.mkdir(parents=True, exist_ok=True)
    lock = opts.folder / "frozen.json"
    if opts.action == "freeze":
        validate_splits()
        with lock.open("x") as f:
            json.dump(version(), f, indent=2)
        return
    if opts.action == "test":
        validate_splits()
        require(version() == read(lock), "depth method changed since freeze")
    for mode in ["sparse", "continuous"]:
        res = score(opts.action, mode)
        dst = opts.folder / f"{opts.action}_{mode}.json"
        with dst.open("x" if opts.action == "test" else "w") as f:
            json.dump(res, f, indent=2, allow_nan=False)
        print(mode, res["counts"])
        for name, row in res["metrics"].items():
            if name in ("flat", "corrected_plane", "depth", "tracked", "confirmed", "gap_only", "forward_depth"):
                print(
                    name,
                    *(
                        row[k]
                        for k in (
                            "observations",
                            "matched",
                            "recall_pct",
                            "matched_predictions_pct",
                            "median_m",
                            "id_switches",
                            "coast_matched",
                        )
                    ),
                )
        print(res["paired"])


if __name__ == "__main__":
    main()
