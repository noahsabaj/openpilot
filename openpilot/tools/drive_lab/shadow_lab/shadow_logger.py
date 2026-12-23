"""Passive shadow-mode analyzer: compare E2EUrbanPlanner vs Stock Scarab + 360° BEV alerts on real clips.

Strictly passive (`dashcamOnly = True`, zero actuation outputs). Runs on Sets E (61) and S (32),
with a read-only `--forester-rlog` hook for future 2023 Forester Sport dashcam recordings.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Dispatch before importing either model runtime. Never mix the two capnp schema roots.
if __name__ == "__main__" and any(arg.split("=")[0] in ("--forester-rlog", "--public-corpus") for arg in sys.argv[1:]):
    home = Path(__file__).absolute().parents[1]
    dbc = home / "opendbc-forester"
    exe = dbc / ".venv/bin/python"
    if not exe.is_file():
        raise SystemExit("Install the isolated passive opendbc environment first.")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join((str(home), str(dbc))), "PYTHONNOUSERSITE": "1"}
    os.execve(str(exe), [str(exe), "-B", "-m", "forester.passive", *sys.argv[1:]], env)

import numpy as np
import torch
import torch.nn.functional as F

ADV = Path(__file__).absolute().parents[1]
if str(ADV) not in sys.path:
    sys.path.insert(0, str(ADV))

from e2e_planner.causal import cached, checksum
from e2e_planner.model import E2EUrbanPlanner
from e2e_planner.train_offline import make_av2_route_vec

PROBE_V1 = ADV / "study/probe"
PROBE_V2 = ADV / "study/probe_v2"
DEFAULT_CKPT = ADV / "e2e_planner/ckpt_offline_causal.pt"
CONFLICT_BEV = ADV / "../../outputs/Drive-Lab/results/shadow/past-ring.json"
DEFAULT_OUT = ADV / "../../outputs/Drive-Lab/results/shadow/shadow-events.jsonl"
# The checkpoint holds one of three training seeds, but its dev_policy was calibrated on the average of all three.
# These stop thresholds are calibrated on the single network's own development outputs, by checkpoint SHA-256.
SINGLE_SEED_TAU = {"71b0ef8a0371e6357bb47269277d6a3266750d421ff1baa6162977fc6bd67279": 0.58}


def _resize_one_chw(img_hwc: np.ndarray, size_hw: tuple[int, int]) -> torch.Tensor:
    x = torch.from_numpy(np.transpose(img_hwc, (2, 0, 1)).astype(np.float32) / 255.0).unsqueeze(0)
    if x.shape[2:] != size_hw:
        x = F.interpolate(x, size=size_hw, mode="bilinear", align_corners=False)
    return x


def stop_threshold(path: Path, policy: dict) -> float:
    return SINGLE_SEED_TAU.get(checksum(path), float(policy.get("tau", 0.5)))


def brake_disagreement(p_stop: float, tau: float, v0: float, scarab_last_step_m: float) -> bool:
    """One model wants to stop while the other keeps going. Two models that both hold a stopped car agree."""
    planner_stops = p_stop >= tau
    return bool((planner_stops and v0 >= 1.5 and scarab_last_step_m > 2.5) or (not planner_stops and scarab_last_step_m <= 1.0))


def _load_bev_alerts() -> dict[str, dict]:
    data = json.loads(CONFLICT_BEV.read_text())
    if data["schema"] != "ring-before-decision-v1" or data["feature_hash"] != checksum(PROBE_V1 / "test_features.npz"):
        raise ValueError("rebuild the time-aligned camera sidecar")
    out = {}
    for cid, rows in data["cases"].items():
        alerts = rows["alerts"]
        out[cid] = {
            "bev_alert_count": int(len(alerts)),
            "bev_min_ttc_s": min((float(a["ttc_s"]) for a in alerts if a.get("ttc_s") is not None), default=None),
            "bev_kinds": sorted({str(a["kind"]) for a in alerts}),
        }
    return out


def main():
    p = argparse.ArgumentParser(
        description=__doc__,
        epilog="For passive CAN data use --forester-rlog LOCAL_FILE [--trace] [--out NEW.json]. Use --public-corpus PATH for pinned recordings.",
    )
    p.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = p.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    torch.set_num_threads(1)
    model = E2EUrbanPlanner()
    model.load_state_dict(ck["state_dict"])
    model.eval()
    sc_mean = np.asarray(ck["sc_mean"], dtype=np.float32)
    sc_std = np.asarray(ck["sc_std"], dtype=np.float32)
    tau = stop_threshold(args.ckpt, ck.get("dev_policy", {}))

    z_feat = np.load(PROBE_V1 / "test_features.npz")
    z_rgb = np.load(PROBE_V2 / "test_rgb.npz")
    cases = json.loads((PROBE_V1 / "test_meta.json").read_text())["cases"]
    v0_input = cached("test")
    narrow = z_rgb["rgb_narrow"][:, -1]
    upper = z_rgb["rgb_upper"]
    bev_map = _load_bev_alerts()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    events = []
    with torch.no_grad():
        for i, cm in enumerate(cases):
            if cm["study"] not in ("E", "S"):
                continue
            cid = cm["case"]
            sc_xy = z_feat["scarab_xy"][i].astype(np.float32)
            v0 = float(v0_input[i])
            sc_last = float(np.linalg.norm(sc_xy[4] - sc_xy[3]))
            h_std = torch.from_numpy(((z_feat["hidden"][i] - sc_mean) / sc_std).astype(np.float32)).unsqueeze(0)
            img_n = _resize_one_chw(narrow[i], (64, 128))
            img_u = _resize_one_chw(upper[i], (48, 128))
            route = torch.from_numpy(make_av2_route_vec(np.array([v0])))

            out_s = model(img_n, img_u, route, scarab_hidden=h_std, has_scarab=torch.ones(1))
            out_r = model(img_n, img_u, route, scarab_hidden=None, has_scarab=torch.zeros(1))

            p_stop = float(torch.sigmoid(out_s["stop_logit"]).item())
            p_stop_rgb = float(torch.sigmoid(out_r["stop_logit"]).item())
            decel = float(out_s["decel_mps2"].item())
            plan_xy = out_s["plan_xy"][0].numpy()

            # Divergence flags (computed strictly from model outputs, NOT ground truth!).
            steer_div_m = float(abs(plan_xy[4, 1] - sc_xy[4, 1]))
            lon_div_m = float(abs(plan_xy[4, 0] - sc_xy[4, 0]))
            brake_disagree = brake_disagreement(p_stop, tau, v0, sc_last)
            ablation_changed = bool(abs(p_stop - p_stop_rgb) >= 0.35)
            bev = bev_map.get(cid)

            # Priority score for mining into DAgger / human shadow review queue. Camera alerts are reported beside it and never
            # added, because only some clips have camera coverage.
            score = (
                (2.0 if brake_disagree else 0.0)
                + (1.0 if ablation_changed else 0.0)
                + min(steer_div_m / 3.0, 2.0)
                + min(lon_div_m / 18.0, 1.5)
            )
            # Read targets only after every prediction and ranking field has been finalized.
            obs_xy = z_feat["obs_xy"][i].astype(np.float32)
            obs_last = float(np.linalg.norm(obs_xy[4] - obs_xy[3]))
            events.append(
                {
                    "case": cid,
                    "study": cm["study"],
                    "panel": cm["panel"],
                    "subtype": cm.get("subtype", ""),
                    "v0_mps": round(v0, 2),
                    "e2e_p_stop": round(p_stop, 4),
                    "e2e_p_stop_rgb_only": round(p_stop_rgb, 4),
                    "e2e_decel_mps2": round(decel, 3),
                    "scarab_last_step_m": round(sc_last, 2),
                    "scarab_end_x_m": round(float(sc_xy[4, 0]), 2),
                    "e2e_end_x_m": round(float(plan_xy[4, 0]), 2),
                    "steer_div_5s_m": round(steer_div_m, 2),
                    "lon_div_5s_m": round(lon_div_m, 2),
                    "brake_disagree": brake_disagree,
                    "scarab_ablation_changed": ablation_changed,
                    "bev_available": bev is not None,
                    "bev_alert_kinds": bev["bev_kinds"] if bev else [],
                    "bev_alert_count": bev["bev_alert_count"] if bev else None,
                    "bev_min_ttc_s": bev["bev_min_ttc_s"] if bev else None,
                    "divergence_score": round(float(score), 3),
                    "posthoc_obs_stopped": bool(obs_last <= 1.0),
                    "posthoc_gt_stop_miss_scarab": bool(obs_last <= 1.0 and sc_last > 2.5),
                }
            )

    with args.out.open("w") as fh:
        for ev in events:
            fh.write(json.dumps(ev, allow_nan=False) + "\n")
    print(f"Wrote {len(events)} passive shadow events to {args.out}", flush=True)


if __name__ == "__main__":
    main()
