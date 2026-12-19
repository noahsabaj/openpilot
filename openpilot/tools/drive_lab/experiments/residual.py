"""Post-hoc CPU study of support-limited trajectory correction. Separate from simulator training.

Select on the original AV2 training and development folds only. The 125 recorded
cases are previously inspected regressions. The simulated holdout is never read.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from e2e_planner.causal import cached, checksum

ROOT = Path("study")
REPORTS = Path("../../outputs/Drive-Lab/results")
WORK = Path("experiments/run/residual")
KEYS = ("motion", "perception", "combined")
PENALTIES = (0.5, 2.0, 8.0, 32.0, 128.0, 512.0)
# Include the untouched model and require a one percent development gain to accept a correction.
FLOOR = 0.01


def read(p):
    return json.loads(p.read_text())


def matrix(data, v, mode):
    speed = np.asarray(v, dtype=float)
    base = np.asarray(data["scarab_xy"], dtype=float)
    kin = np.c_[speed, base.reshape(len(speed), -1), base[:, :, 0] - speed[:, None] * np.arange(1, 6)]
    vis = np.column_stack([data[k] for k in ("hidden", "feat_delta1s", "feat_delta2s", "parsed")]).astype(float)
    if mode == "motion":
        return kin
    if mode == "perception":
        return vis
    if mode == "combined":
        return np.column_stack([kin, vis])
    raise ValueError("unsupported features")


def embed(x, fit):
    m = x[fit].mean(axis=0)
    sd = x[fit].std(axis=0)
    scale = np.where(sd < 1.0e-5, 1.0, sd)
    return np.clip((x - m) / scale, -5.0, 5.0), m, scale


def kernel(x, anchors, mode):
    # Keep motion and perception equally weighted even though their dimensions differ.
    if mode == "combined":
        return 0.5 * kernel(x[:, :16], anchors[:, :16], "motion") + 0.5 * kernel(x[:, 16:], anchors[:, 16:], "perception")
    return x @ anchors.T / x.shape[1]


def infer(data, v, state):
    base = np.array(data["scarab_xy"], dtype=float, copy=True)
    mode = str(state["mode"])
    if mode == "reference":
        return base
    allowed = (v >= state["lo"]) & (v <= state["hi"])
    x = matrix(data, v, mode)
    features = np.clip((x - state["mean"]) / state["scale"], -5.0, 5.0)
    corrections = kernel(features[allowed], state["anchors"], mode) @ state["coef"] + state["bias"]
    base[allowed] += corrections.reshape(-1, 5, 2)
    return base


def metrics(path, y):
    delta = np.linalg.norm(path - y, axis=-1)
    return {"n": len(y), "ade_m": round(float(delta.mean()), 5), "endpoint_m": round(float(delta[:, -1].mean()), 5)}


def fit(work=WORK):
    work.mkdir(exist_ok=True, parents=True)
    z = np.load(ROOT / "probe_v2/train_v2.npz", allow_pickle=False)
    speed = cached("train")
    report = read(REPORTS / "e2e-offline-report.json")
    fit = np.asarray(report["split"]["train_rows"])
    dev = np.asarray(report["split"]["dev_rows"])
    if set(fit) & set(dev) or len(fit) != 328 or len(dev) != 82:
        raise ValueError("wrong folds")
    lo, hi = float(speed[fit].min()), float(speed[fit].max())
    base = z["scarab_xy"].astype(float)
    labels = z["obs_xy"].astype(float)
    target = (labels[fit] - base[fit]).reshape(len(fit), 10)
    bias = target.mean(axis=0)
    result = [dict(mode="reference", penalty=None, **metrics(base[dev], labels[dev]))]
    best = result[0]["ade_m"] * (1 - FLOOR)
    state = dict(mode="reference", lo=lo, hi=hi)
    for mode in KEYS:
        x, mean, scale = embed(matrix(z, speed, mode), fit)
        anchors = x[fit]
        gram = kernel(anchors, anchors, mode)
        for penalty in PENALTIES:
            coef = np.linalg.solve(gram + np.eye(len(fit)) * penalty, target - bias)
            params = dict(mode=mode, penalty=penalty, lo=lo, hi=hi, coef=coef, bias=bias, anchors=anchors, mean=mean, scale=scale)
            pred = infer(z, speed, params)
            row = dict(mode=mode, penalty=penalty, **metrics(pred[dev], labels[dev]))
            result.append(row)
            if row["ade_m"] < best:
                best = row["ade_m"]
                state = params
    model = work / "residual.npz"
    if model.exists():
        raise FileExistsError("model already locked")
    np.savez_compressed(model, **state)
    plan = dict(
        study="Exploratory fitting after inspecting distribution shift on the existing cases.",
        features=list(KEYS),
        penalties=PENALTIES,
        minimum_relative_gain=FLOOR,
        fit_n=len(fit),
        dev_n=len(dev),
        chosen=state["mode"],
        penalty=state.get("penalty"),
        speed_range_mps=[lo, hi],
        seed_folds=report["split"],
        development=result,
        weights_sha256=checksum(model),
        source_sha256=checksum(Path(__file__)),
    )
    (work / "fit.json").write_text(json.dumps(plan, indent=2, allow_nan=False) + "\n")
    print("locked", plan["chosen"], plan["penalty"], "baseline", result[0]["ade_m"], "best", min(x["ade_m"] for x in result))


def regression(work=WORK):
    lock = read(work / "fit.json")
    if checksum(work / "residual.npz") != lock["weights_sha256"] or checksum(Path(__file__)) != lock["source_sha256"]:
        raise ValueError("model or method changed after fit")
    params = dict(np.load(work / "residual.npz", allow_pickle=False))
    z = np.load(ROOT / "probe/test_features.npz", allow_pickle=False)
    inputs = {k: z[k] for k in ("scarab_xy", "hidden", "feat_delta1s", "feat_delta2s", "parsed")}
    speed = cached("test")
    pred = infer(inputs, speed, params)
    base = inputs["scarab_xy"].astype(float)
    supported = (speed >= params["lo"]) & (speed <= params["hi"])
    np.testing.assert_array_equal(pred[~supported], base[~supported])
    y = z["obs_xy"]
    rows = read(ROOT / "probe/test_meta.json")["cases"]
    group = np.array([x["study"] for x in rows])
    scores = {}
    for study in ("C", "E", "S", "all"):
        mask = np.ones(len(y), bool) if study == "all" else group == study
        scores[study] = dict(
            reference=metrics(base[mask], y[mask]),
            adjusted=metrics(pred[mask], y[mask]),
            unsupported=int((mask & ~supported).sum()),
            above=int((mask & (speed > params["hi"])).sum()),
        )
    results = dict(fit=lock, regression=scores)
    (REPORTS / "provenance/residual.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    lo, hi = lock["speed_range_mps"]
    lines = [
        "# Speed coverage and a bounded correction",
        "",
        f"The 328 training speeds ranged from {lo:.4f} to {hi:.2f} m/s. Of 32 C-series clips, {scores['C']['above']} started above that range. "
        "The original neural path head struggled especially in this group.",
        "",
        "This was an exploratory experiment after inspecting the regression results. A regularized model learns errors relative to Scarab paths. "
        "Only past speed, existing Scarab forecasts and current or prior model features are available at inference. Outside the training range the path must equal the unmodified reference exactly.",
        "",
        f"Selection used 82 development cases. The reference error was {lock['development'][0]['ade_m']:.3f} m. "
        f"The best development error among the reference and 18 candidates was {min(d['ade_m'] for d in lock['development']):.3f} m. "
        f"The selected mode was `{lock['chosen']}`. A candidate needed at least 1% lower average displacement error to replace the reference.",
        "",
        "| Regression group | Cases | Outside support | Scarab error | Selected error |",
        "|---|---:|---:|---:|---:|",
    ]
    for group, item in scores.items():
        lines.append(
            f"| {group} | {item['reference']['n']} | {item['unsupported']} | {item['reference']['ade_m']:.3f} m | {item['adjusted']['ade_m']:.3f} m |"
        )
    lines += [
        "",
        "No recorded benchmark case was used to fit coefficients or select the regularization penalty. "
        "The experiment design was motivated by these cases, so the table cannot establish an independent gain. The simulator and the vehicle reader do not use this correction.",
        "",
        "[Fit and scores](residual.json) · [Full forecast comparison](forecast-audit.md)",
    ]
    (REPORTS / "provenance/residual.md").write_text("\n".join(lines) + "\n")
    print(*lines[10:14], sep="\n")


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["fit"]:
        fit()
    elif sys.argv[1:] == ["score"]:
        regression()
    else:
        raise SystemExit("Choose fit or score")
