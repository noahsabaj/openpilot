"""Independent CPU replay of the three offline seeds and five-point forecast comparison.

Open-loop only. This never touches the MetaDrive checkpoint ranking or sealed answers.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from e2e_planner.causal import METHOD, cached, checksum
from e2e_planner.model import E2EUrbanPlanner
from e2e_planner.train_offline import (
    CKPT_PATH,
    OUT_DIR,
    PROBE_V1,
    PROBE_V2,
    apply_continuous_policy,
    make_av2_route_vec,
    resize_batch_nchw,
)
from study.probe_train import roc_auc


def read(p):
    return json.loads(p.read_text())


def require(ok, why):
    if not ok:
        raise ValueError(why)


def score(paths, truth, eligible):
    errors = np.linalg.norm(paths[eligible] - truth[eligible], axis=2)
    return dict(
        n=len(errors),
        ade_m=round(float(errors.mean()), 4),
        endpoint_m=round(float(errors[:, -1].mean()), 4),
        median_ade_m=round(float(np.median(errors.mean(1))), 4),
    )


@torch.no_grad()
def outputs(modelset, rgb, hidden, v0):
    narrow = resize_batch_nchw(rgb["rgb_narrow"][:, -1], (64, 128))
    upper = resize_batch_nchw(rgb["rgb_upper"], (48, 128))
    route = torch.from_numpy(make_av2_route_vec(v0))
    p = []
    for net in modelset:
        output = net(
            narrow,
            upper,
            route,
            scarab_hidden=hidden,
            has_scarab=torch.ones(len(v0)) if hidden is not None else torch.zeros(len(v0)),
        )
        p.append(
            (output["plan_xy"].numpy(), torch.sigmoid(output["stop_logit"]).numpy(), np.clip(output["decel_mps2"].numpy(), 0, 3.5))
        )
    return tuple(np.mean(values, axis=0) for values in zip(*p, strict=True))


def run():
    torch.set_num_threads(1)
    ref = read(OUT_DIR / "e2e-offline-report.json")
    require(checksum(CKPT_PATH) == ref["checkpoint_sha256"], "working checkpoint changed")
    best = torch.load(CKPT_PATH, map_location="cpu", weights_only=True)
    nets = []
    version = {}
    for seed in range(20261219, 20261222):
        path = CKPT_PATH.with_name(f"causal_seed_{seed}.pt")
        state = torch.load(path, map_location="cpu", weights_only=True)
        require(state["motion"] == METHOD and state["seed"] == seed, "unexpected checkpoint")
        net = E2EUrbanPlanner()
        net.load_state_dict(state["state_dict"])
        nets.append(net.eval())
        version[path.name] = checksum(path)
    train = np.load(PROBE_V2 / "train_v2.npz", allow_pickle=False)
    train_meta = read(PROBE_V2 / "train_v2_meta.json")["clips"]
    dev = np.array(ref["split"]["dev_rows"])
    fit = np.array(ref["split"]["train_rows"])
    require(not set(dev) & set(fit) and sorted(list(fit) + list(dev)) == list(range(410)), "bad train split")
    hid = train["hidden"].astype(np.float32)
    mean = hid[fit].mean(0)
    sd = hid[fit].std(0)
    sd[sd < 1.0e-5] = 1.0
    np.testing.assert_allclose(mean, best["sc_mean"].numpy(), atol=1.0e-5)
    np.testing.assert_allclose(sd, best["sc_std"].numpy(), atol=1.0e-5)

    def normalize(x):
        return torch.from_numpy(((x - mean) / sd).astype(np.float32))

    dxy, dp, da = outputs(nets, {k: train[k][dev] for k in ("rgb_narrow", "rgb_upper")}, normalize(hid[dev]), cached("train")[dev])
    y = np.array([r["regime"] in ("sig_stop", "stop", "hold_still") for r in train_meta])[dev]
    dev_auc = float(roc_auc(y, dp))
    error = float(np.linalg.norm(dxy - train["obs_xy"][dev], axis=-1).mean())
    mae = float(np.abs(da - np.clip(train["opt_decel"][dev], 0, 3.5)).mean())
    for measured, key in [(error, "dev_plan_ade_m"), (mae, "dev_decel_mae"), (dev_auc, "dev_stop_auc")]:
        require(abs(measured - ref[key]) < 0.003, "CPU replay does not match " + key)
    recorded = np.load(PROBE_V1 / "test_features.npz", allow_pickle=False)
    rgb = np.load(PROBE_V2 / "test_rgb.npz", allow_pickle=False)
    speed = cached("test")
    raw, p, a = outputs(nets, rgb, normalize(recorded["hidden"]), speed)
    raw_rgb, _, _ = outputs(nets, rgb, None, speed)
    corrected = np.array(
        [
            apply_continuous_policy(path, float(prob), float(decel), ref["dev_policy"])
            for path, prob, decel in zip(recorded["scarab_xy"], p, a, strict=True)
        ]
    )
    # Load the observed futures only after all candidate predictions are complete.
    test = read(PROBE_V1 / "test_meta.json")["cases"]
    truth = recorded["obs_xy"]
    rows = {
        r["case"]: r
        for root in (Path("bench"), Path("study"), Path("study/signals"))
        for r in read(root / "results/trajectories.json")
    }
    require(len(test) == len(rows) == 125, "incomplete regression suite")
    actual = np.asarray([rows[x["case"]]["observed"] for x in test])
    np.testing.assert_allclose(actual, truth, atol=1.0e-4)
    paths = {k: np.asarray([rows[x["case"]]["forecasts"][k] for x in test]) for k in ("ChatGPT session", "Springbok", "Scarab")}
    np.testing.assert_allclose(paths["Scarab"], recorded["scarab_xy"], atol=1.0e-4)
    paths.update(
        {"RGB and past motion": raw_rgb, "RGB, motion and Scarab features": raw, "Scarab path with learned adjustment": corrected}
    )
    require(all(np.isfinite(a).all() and a.shape == (125, 5, 2) for a in paths.values()), "nonfinite forecast")
    out = {}
    for study in ("C", "E", "S", "all"):
        ok = np.array([study == "all" or m["study"] == study for m in test])
        out[study] = {k: score(z, actual, ok) for k, z in paths.items()}
    data = dict(
        n=125,
        version=version,
        dev_cpu=dict(ade_m=error, stop_auc=dev_auc, decel_mae=mae),
        scores=out,
        purpose="Regression only. Different input modalities and training histories. No screening on these scores.",
    )
    (OUT_DIR / "provenance").mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "provenance/forecast-audit.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    lines = [
        "# Direct forecasts versus adjusted paths",
        "",
        "Each path has five positions in meters, one for each future second. The table shows mean displacement error. Lower is better. The pooled column weights each recorded case equally.",
        "",
        "| Forecast | C · 32 | E · 61 | S · 32 | All 125 | Final point |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k in paths:
        lines.append(
            "| " + k + " | " + " | ".join(f"{out[g][k]['ade_m']:.2f} m" for g in out) + f" | {out['all'][k]['endpoint_m']:.2f} m |"
        )
    lines.extend(
        [
            "",
            "The ChatGPT row uses the previously sealed session forecasts. The other reference rows use archived model outputs. The direct planner is the average of three offline checkpoints. "
            "One version consumes images and causal motion with nominal straight route features. One also uses Scarab hidden features. The last row adjusts deceleration along the existing Scarab forecast.",
            "",
            "The groups have different driving conditions and the models receive different inputs. These regression cases were previously inspected. "
            "The results do not measure crash avoidance. No forecast row selects the closed-loop simulator checkpoint.",
            "",
            f"An independent CPU replay reproduced the development stop AUC of {dev_auc:.4f}, average displacement error of {error:.3f} m and deceleration error of {mae:.3f} m/s².",
            "",
            "[Machine-readable results](forecast-audit.json) · [Original receipts](receipts.json)",
        ]
    )
    (OUT_DIR / "provenance/forecast-audit.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[6:12]))


if __name__ == "__main__":
    run()
