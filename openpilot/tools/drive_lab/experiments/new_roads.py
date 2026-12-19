"""Out-of-sample open-loop check. Separate prediction, locking and scoring processes.

Uses the remaining AV2 validation recordings without local camera frames at
registration. This is a convenience sample, not a random draw from every road.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.feather as ft

from e2e_planner.causal import av2_speed, checksum
from experiments.residual import infer

STUDY = Path("study")
CACHE = STUDY / "raw"
HOME = Path("experiments/run/new_roads")
RES = HOME.parent / "residual"
OUT = Path("../../outputs/Drive-Lab/results/provenance")
NAMES = ("Scarab", "Springbok", "Support-limited correction", "RGB and motion", "RGB, motion and Scarab features", "Constant speed")


def read(path):
    return json.loads(path.read_text())


def check(ok, message):
    if not ok:
        raise ValueError(message)


def lock(path, value):
    with path.open("x") as f:
        json.dump(value, f, allow_nan=False, indent=2)
        f.write("\n")


def sources():
    files = [Path("experiments") / n for n in ("new_roads.py", "residual.py", "forecast_audit.py")]
    files += [Path("e2e_planner") / n for n in ("causal.py", "model.py", "train_offline.py", "ckpt_offline_causal.pt")]
    files += [Path("e2e_planner") / f"causal_seed_{s}.pt" for s in range(20261219, 20261222)]
    files += [STUDY / "probe_extract.py", STUDY / "extract_v2.py", RES / "residual.npz", RES / "fit.json"]
    return {str(x): checksum(x) for x in files}


def register():
    HOME.mkdir(exist_ok=True, parents=True)
    fit = read(RES / "fit.json")
    check(
        fit["source_sha256"] == checksum(Path("experiments/residual.py"))
        and fit["weights_sha256"] == checksum(RES / "residual.npz"),
        "method changed",
    )
    remaining = set((STUDY / "records.txt").read_text().splitlines())
    for rel in (
        "selection.json",
        "signals/selection.json",
        "rings/sample.json",
        "rings_extra/sample.json",
        "probe_v2/train_v2_meta.json",
        "probe/train_meta.json",
    ):
        obj = read(STUDY / rel)
        remaining -= {item["record"] for item in obj.get("clips", list(obj.values()))}
    records = {s for s in remaining if not any((CACHE / s / "sensors/cameras").glob("*/*.jpg"))}
    check(len(records) > 0 and all(re.fullmatch(r"val/[a-f0-9-]{36}/", s) for s in records), "empty or invalid list")
    design = dict(
        source=sources(),
        models=NAMES,
        cases={f"U{i:02d}": s for i, s in enumerate(sorted(records), 1)},
        anchor_s=6,
        history_frames=41,
        primary="five-point mean displacement error, correction versus Scarab",
        filter="Exclude previously used logs and recordings with locally stored camera frames. Require aligned sensors and complete pose clock.",
        interval="10000 paired bootstrap draws by recording",
    )
    lock(HOME / "design.json", design)
    print("locked", len(records), "eligible records of", len(remaining), "remaining IDs", checksum(HOME / "design.json"))


def inputs(client, record):
    import cv2
    from openpilot.common.transformations.model import (
        medmodel_intrinsics,
        sbigmodel_intrinsics,
    )
    from openpilot.tools.trajectory_lab.av2_packets import CAMERAS, projection

    from study.extract_v2 import upper_fov_rgb_from_bgr, yuv6_to_rgb128x256
    from study.probe_extract import (
        _encode_bytes,
        _ensure_calibration,
        _s3_bytes,
        _s3_list,
    )

    folder = CACHE / record
    # Preflight uses timestamps and calibration only.
    times = ft.read_table(folder / "city_SE3_egovehicle.feather", columns=["timestamp_ns"])["timestamp_ns"].to_numpy()
    if min(np.diff(times)) <= 0 or max(np.diff(times)) >= 80_000_000:
        return None, "pose clock"
    if not _ensure_calibration(client, record):
        return None, "calibration"
    transforms = [projection(folder, c, k) for c, k in zip(CAMERAS, (medmodel_intrinsics, sbigmodel_intrinsics), strict=True)]
    streams = []
    for sensor in CAMERAS:
        prefix = record + "sensors/cameras/" + sensor + "/"
        stamps = sorted(int(Path(k).stem) for k in _s3_list(client, prefix) if k.endswith(".jpg"))
        streams.append(np.asarray(stamps, dtype=np.int64))
    front, wide = streams
    if min(map(len, streams)) < 41:
        return None, "insufficient images"
    anchor = int(times[0]) + 6_000_000_000
    for k in np.argsort(abs(front - anchor))[:15]:
        if k < 40 or abs(front[k] - anchor) > 400_000_000:
            continue
        clock = front[k - 40 : k + 1]
        aligned = wide[np.argmin(abs(clock[:, None] - wide), axis=1)]
        skew = int(np.max(abs(aligned - clock)))
        if skew > 10_000_000 or min(np.diff(aligned)) <= 0 or max(abs(np.diff(clock) - 50_000_000)) >= 2_000_000:
            continue
        end = int(max(clock[-1], aligned[-1]))
        if end + 5_000_000_000 >= int(times[-1]):
            continue
        break
    else:
        return None, "synchronization"

    def load(item):
        i, view, stamp = item
        jpg = _s3_bytes(client, record + "sensors/cameras/" + CAMERAS[view] + "/" + str(stamp) + ".jpg")
        value = _encode_bytes(jpg, transforms[view])
        upper = None
        if view == 0 and i == 40:
            upper = upper_fov_rgb_from_bgr(
                cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
            )
        return value, upper

    keys = [(i, k, int(t)) for i, pair in enumerate(zip(clock, aligned, strict=True)) for k, t in enumerate(pair)]
    check(len(keys) == 82 and all(item[-1] <= end for item in keys), "future exposure")
    with ThreadPoolExecutor(max_workers=6) as pool:
        images = list(pool.map(load, keys))
    frames = np.stack([v for v, _ in images]).reshape(41, 2, 6, 128, 256)
    # Past-only pose secant. No future displacement in any model feature.
    speed = av2_speed(folder, end)
    return dict(
        frames=frames,
        at=end,
        v0=speed,
        skew_ns=skew,
        rgb_upper=images[-2][1],
        rgb_narrow=np.stack([yuv6_to_rgb128x256(frames[j, 0]) for j in (20, 40)]),
    ), None


def predict(plan):
    import cv2
    from openpilot.selfdrive.modeld.parse_model_outputs import Parser
    from openpilot.tools.trajectory_lab.compare import session

    from study.extract_v2 import run_springbok_features
    from study.probe_extract import _http_session, run_scarab_features

    cv2.setNumThreads(1)
    models = Path(os.environ["MODELS"])
    scarab = session(models, "Scarab", threads=2)
    springbok = session(models, "Springbok", threads=2)
    model = dict(np.load(RES / "residual.npz", allow_pickle=False))
    client = _http_session()
    for key, record in plan["cases"].items():
        f = HOME / (key + ".npz")
        if f.exists() or f.with_suffix(".excluded").exists():
            continue
        sample, reason = inputs(client, record)
        if reason:
            lock(f.with_suffix(".excluded"), dict(reason=reason))
            print(key, "excluded", reason, flush=True)
            continue
        frames = sample.pop("frames")
        features = run_scarab_features(scarab, Parser(), frames)
        ref = run_springbok_features(springbok, Parser(), frames)["sp_xy"]
        corrected = infer({k: z[None] for k, z in features.items()}, np.asarray([sample["v0"]]), model)[0]
        tmp = f.with_suffix(".partial.npz")
        np.savez_compressed(tmp, **sample, **features, sp_xy=ref, corrected=corrected, input_sha=hashlib.sha256(frames).hexdigest())
        tmp.replace(f)
        print(key, "predicted", flush=True)
    client.close()


def seal(plan):
    import torch

    from e2e_planner.model import E2EUrbanPlanner
    from experiments.forecast_audit import outputs

    torch.set_num_threads(1)
    rows = {}
    excluded = {}
    for k in plan["cases"]:
        f = HOME / (k + ".npz")
        if f.with_suffix(".excluded").is_file():
            excluded[k] = read(f.with_suffix(".excluded"))
            continue
        with np.load(f, allow_pickle=False) as arr:
            rows[k] = dict(arr)
    check(rows and len(rows) + len(excluded) == len(plan["cases"]), "incomplete predictions")
    standard = torch.load("e2e_planner/ckpt_offline_causal.pt", map_location="cpu", weights_only=True)
    nets = []
    for seed in range(20261219, 20261222):
        net = E2EUrbanPlanner()
        net.load_state_dict(torch.load(f"e2e_planner/causal_seed_{seed}.pt", map_location="cpu", weights_only=True)["state_dict"])
        nets.append(net.eval())

    def stack(key):
        return np.stack([row[key] for row in rows.values()])

    speed = stack("v0")
    rgb = {k: stack(k) for k in ("rgb_narrow", "rgb_upper")}
    hidden = (torch.from_numpy(stack("hidden")) - standard["sc_mean"]) / standard["sc_std"]
    direct = outputs(nets, rgb, hidden, speed)[0]
    image = outputs(nets, rgb, None, speed)[0]
    results = {}
    for i, (key, r) in enumerate(rows.items()):
        constant = np.column_stack([np.arange(1, 6) * r["v0"], np.zeros(5)])
        paths = [r["scarab_xy"], r["sp_xy"], r["corrected"], image[i], direct[i], constant]
        check(np.isfinite(paths).all(), "invalid model output")
        results[key] = dict(
            plots={k: v.tolist() for k, v in zip(NAMES, paths, strict=True)},
            at=int(r["at"]),
            speed=float(r["v0"]),
            skew_ms=float(r["skew_ns"]) * 1.0e-6,
            input_sha256=str(r["input_sha"]),
        )
    lock(HOME / "forecasts.json", dict(results=results, excluded=excluded, design_sha256=checksum(HOME / "design.json")))
    lock(HOME / "receipt.json", dict(sha256=checksum(HOME / "forecasts.json"), n=len(results)))
    print("sealed", len(rows), "excluded", len(excluded), checksum(HOME / "forecasts.json"))


def score(plan):
    from study.probe_extract import load_pose_table, pose_path_local

    receipt = read(HOME / "receipt.json")
    forecasts = read(HOME / "forecasts.json")
    check(
        receipt["sha256"] == checksum(HOME / "forecasts.json") and forecasts["design_sha256"] == checksum(HOME / "design.json"),
        "receipt changed",
    )
    rows = []
    for key, r in forecasts["results"].items():
        epoch, t, p, yaw = load_pose_table(CACHE / plan["cases"][key])
        y = pose_path_local(t, p, yaw, (r["at"] - int(epoch)) * 1.0e-9)
        err = {k: np.linalg.norm(path - y, axis=1) for k, path in r["plots"].items()}
        rows.append(
            dict(
                key=key,
                speed=r["speed"],
                ade={k: float(v.mean()) for k, v in err.items()},
                endpoint={k: float(v[-1]) for k, v in err.items()},
            )
        )
    draws = np.random.default_rng(40485).integers(len(rows), size=(10000, len(rows)))
    estimates = {}
    for name in NAMES:
        values = np.asarray([r["ade"][name] for r in rows])
        delta = np.asarray([r["ade"][name] - r["ade"]["Scarab"] for r in rows])
        estimates[name] = dict(
            mean=round(float(values.mean()), 3),
            median=round(float(np.median(values)), 3),
            endpoint=round(float(np.mean([r["endpoint"][name] for r in rows])), 3),
            change_vs_scarab=round(float(delta.mean()), 3),
            delta_95m=np.quantile(delta[draws].mean(1), [0.025, 0.975]).round(3).tolist(),
        )
    report = dict(
        seal=receipt,
        total=len(plan["cases"]),
        exclusions=forecasts["excluded"],
        metrics=estimates,
        cases=rows,
        max_input_skew_ms=max(r["skew_ms"] for r in forecasts["results"].values()),
    )
    lock(OUT / "additional-forecasts.json", report)
    lines = [
        "# Additional road recordings",
        "",
        f"The locked models made five-second forecasts for {len(rows)} of {len(plan['cases'])} additional AV2 recordings. "
        "Records were absent from earlier scoring and had no camera frames in the local cache at registration. The cohort is the remainder after earlier study selection. It is not a population sample.",
        "",
        "The anchor was the frame group nearest six seconds with 41 synchronized forward pairs. Motion estimates end at the latest included exposure. "
        "The predictions were hashed before the score process read the observed future. Errors are in meters. Lower is better.",
        "",
        "| Model | Mean error | Median case error | Final point | Difference from Scarab | Paired 95% interval |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, res in estimates.items():
        lo, hi = res["delta_95m"]
        lines.append(
            f"| {name} | {res['mean']:.3f} | {res['median']:.3f} | {res['endpoint']:.3f} | {res['change_vs_scarab']:+.3f} | {lo:+.3f} to {hi:+.3f} |"
        )
    lines += [
        "",
        "The main comparison is the speed-limited residual correction versus unmodified Scarab. Intervals resample complete records 10,000 times. "
        "The remaining comparisons are descriptive. These are recorded-path errors and do not measure closed-loop driving.",
        "",
        f"Forecast SHA-256 `{receipt['sha256']}`",
        "",
        "[Per-case errors and exclusions](additional-forecasts.json) · [Method](residual.md)",
        "",
        "Derived from Argoverse 2 by Argo AI LLC under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).",
    ]
    (OUT / "additional-forecasts.md").write_text("\n".join(lines) + "\n")
    print(*lines[8:14], sep="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("register", "predict", "seal", "score"))
    cmd = parser.parse_args().command
    if cmd == "register":
        register()
    else:
        plan = read(HOME / "design.json")
        check(plan["source"] == sources(), "the registered source changed")
        {"predict": predict, "seal": seal, "score": score}[cmd](plan)
