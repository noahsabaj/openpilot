"""Export compact local replay examples with overlays kept separate from the camera pixels.

The source is the same fixed, noncommercial AV2 set as the numerical report.
Example selection uses only annotation counts, never model performance.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from openpilot.tools.surround_lab import depth
from openpilot.tools.surround_lab.av2_score import sweeps
from openpilot.tools.surround_lab.replay import read_image
from openpilot.tools.surround_lab.rig import load_rig, require
from openpilot.tools.surround_lab.transport import from_nv12, to_nv12

from .depth_bench import AV2_GROUND_Z, layout, read, version
from .sectors import near_side

ROOT = Path("../../outputs/Drive-Lab/results/review")
VIEWS = ("FRONT", "FRONT_RIGHT", "RIGHT", "REAR_RIGHT", "REAR_LEFT", "LEFT", "FRONT_LEFT")


def labels(group, poses, table, stamps):
    ns = max(p["ns"] for p in group.values())
    gt = stamps[np.argmin(abs(stamps - group["FRONT"]["ns"]))]
    r, t = poses[ns]
    items = []
    for tag, v in table[gt].values():
        center = r.T @ (v[-1] - t)
        items.append([round(float(center[0]), 2), round(float(center[1]), 2), tag])
    return items


def select(home, boxes, roster):
    by_log = {}
    for key, record in sorted(roster.items()):
        poses, table = sweeps(Path("study/raw") / record)
        frames = read(boxes / key / "boxes.json")["frames"]
        times = np.asarray(sorted(table))
        counts = Counter()
        for group in frames:
            for x, y, tag in labels(group, poses, table, times):
                counts["near"] += int(near_side(x, y))
                counts["person"] += int(tag == "person" and x > 0 and abs(y) <= 16.0)
                counts["rear"] += int(x < 0 and 0.6 * abs(y) < abs(x))
        by_log[key] = counts
    chosen = {}
    for kind in ("near", "person", "rear"):
        code = max((k for k in by_log if k not in chosen), key=lambda k: by_log[k][kind])
        chosen[code] = kind
    return chosen


def replay(key, kind, home, boxes, rec):
    group = read(boxes / key / "boxes.json")["frames"]
    rigs = load_rig(home / key / "rig.json")
    info = {x["role"]: x for x in read(home / key / "rig.json")["cameras"]}
    raw = Path("study/raw") / rec
    poses, table = sweeps(raw)
    times = np.array(sorted(table))
    tracker = depth.MotionFilter()
    rows = []
    out = ROOT / "frames"
    out.mkdir(exist_ok=True, parents=True)
    stamps = []
    for i, frame in enumerate(group):
        ns = max(p["ns"] for p in frame.values())
        stamps.append(ns)
        current = depth.fuse(depth.lift(rigs, frame, ground_z=AV2_GROUND_Z))
        tracks = tracker.step(ns, current, poses[ns])
        views = {}
        # One JPEG atlas per timestamp for local playback. No data is sent to a server.
        atlas = np.zeros((3 * 386, 3 * 512, 3), np.uint8)
        for role, cam in rigs.items():
            name = role.name
            cfg = info[name]
            packet = frame[name]
            path = raw / cfg["directory"] / f"{packet['ns']}.jpg"
            image = read_image(path, cam, cfg["source_size"])
            bgr = from_nv12(to_nv12(image), cam.width, cam.height)
            if name == "FRONT":
                x, y, w, h = 0, 0, 512, 676
            else:
                slot = VIEWS.index(name) - 1
                x, y, w, h = 512 + 512 * (slot % 2), 386 * (slot // 2), 512, 386
            atlas[y : y + h, x : x + w] = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA)
            det = []
            for d in packet["detections"]:
                det.append(
                    dict(
                        label=d["label"],
                        score=round(d["confidence"], 2),
                        box=[
                            round(v / s, 5) for v, s in zip(d["box"], (cam.width, cam.height, cam.width, cam.height), strict=True)
                        ],
                    )
                )
            views[name] = dict(tile=[x, y, w, h], boxes=det, lag=round((ns - packet["ns"]) * 1.0e-6, 2))
        fname = f"{key}-{i:02d}.jpg"
        require(cv2.imwrite(str(out / fname), atlas, [cv2.IMWRITE_JPEG_QUALITY, 85]), "atlas write failed")
        states = [
            dict(
                id=t.track_id,
                tag=t.tag,
                x=round(t.x, 2),
                y=round(t.y, 2),
                sigma=round(t.sigma_m, 2),
                vx=round(t.vx, 2),
                vy=round(t.vy, 2),
                views=[v.name for v in t.roles],
                age=round(t.age_s, 2),
                status=t.visibility,
            )
            for t in tracks
            if t.confirmed
        ]
        rows.append(
            dict(
                image=fname,
                seconds=round((ns - stamps[0]) * 1.0e-9, 3),
                views=views,
                tracks=states,
                labels=labels(frame, poses, table, times),
            )
        )
    print("rendered", key, kind, len(rows), flush=True)
    return dict(id=key, kind=kind, frames=rows)


def main():
    cv2.setNumThreads(1)
    require(version() == read(Path("experiments/run/depth/frozen.json")), "estimator changed")
    home, boxes, roster = layout("test", "continuous")
    chosen = select(home, boxes, roster)
    captures = [replay(k, kind, home, boxes, roster[k]) for k, kind in chosen.items()]
    result = dict(cameras=VIEWS, clips=captures, attribution="Argoverse 2, © Argo AI LLC, CC BY-NC-SA 4.0")
    (ROOT / "replay.js").write_text("const ringReplay = " + json.dumps(result, allow_nan=False, separators=(",", ":")) + ";\n")


if __name__ == "__main__":
    main()
