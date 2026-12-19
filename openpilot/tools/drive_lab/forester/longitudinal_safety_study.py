"""Empirical longitudinal & AEB signal analysis across the 50 public 2023 Forester Sport segments.

Descriptive offline statistics only. No command bounds are derived from these observations.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ADV = Path(__file__).resolve().parents[1]
from opendbc.car.subaru.values import CarControllerParams  # noqa: E402

from .corpus import files, packets
from .passive import validated

SPEED_BINS = [(0.0, 5.0), (5.0, 10.0), (10.0, 15.0), (15.0, 20.0), (20.0, 25.0), (25.0, 40.0)]
BIN_LABELS = ["0-5", "5-10", "10-15", "15-20", "20-25", "25-40"]


def _bin_idx(v_mps: float) -> int:
    for i, (lo, hi) in enumerate(SPEED_BINS):
        if lo <= v_mps < hi:
            return i
    return len(SPEED_BINS) - 1


def _analyze_segment(arg):
    seg_idx, path = arg
    ci, lr, _ = validated(path, public=True)
    rows = {
        b: {"throttle": [], "rpm": [], "brake_active": [], "brake_off": [], "accel_on_gas": [], "accel_on_brake": []}
        for b in BIN_LABELS
    }
    summary = {
        "segment": seg_idx,
        "valid_updates": 0,
        "cruise_enabled_updates": 0,
        "brake_active_updates": 0,
        "cruise_hold_updates": 0,
        "aeb_nonzero_updates": 0,
        "fcw_updates": 0,
        "pcb_off_updates": 0,
        "aeb_status_vals": {},
        "throttle_min_obs": 99999,
        "throttle_max_obs": 0,
        "rpm_max_obs": 0,
        "brake_max_obs": 0,
        "accel_min_mps2": 0.0,
        "accel_max_mps2": 0.0,
    }
    prev_t = None
    prev_v = None
    sample_i = 0

    for t, frames in packets(lr):
        state = ci.update([(t, frames)])
        if not state.canValid:
            continue
        summary["valid_updates"] += 1
        cs = ci.CS
        v = float(state.vEgo)
        a = 0.0
        if prev_t is not None and 0.005 <= (t - prev_t) * 1e-9 <= 0.15:
            a = float(np.clip((v - prev_v) / ((t - prev_t) * 1e-9), -6.0, 5.0))
        prev_t, prev_v = t, v

        aeb = int(cs.es_brake_msg["AEB_Status"])
        if aeb != 0:
            summary["aeb_nonzero_updates"] += 1
        summary["aeb_status_vals"][str(aeb)] = summary["aeb_status_vals"].get(str(aeb), 0) + 1
        if state.stockFcw:
            summary["fcw_updates"] += 1
        if int(cs.es_dashstatus_msg["PCB_Off"]):
            summary["pcb_off_updates"] += 1

        if not state.cruiseState.enabled:
            continue
        summary["cruise_enabled_updates"] += 1
        thr = int(cs.es_distance_msg["Cruise_Throttle"])
        rpm = int(cs.es_status_msg["Cruise_RPM"])
        brk = int(cs.es_brake_msg["Brake_Pressure"])
        brk_act = bool(cs.es_brake_msg["Cruise_Brake_Active"])
        hold = bool(cs.es_status_msg["Cruise_Hold"])
        if brk_act:
            summary["brake_active_updates"] += 1
        if hold:
            summary["cruise_hold_updates"] += 1

        summary["throttle_min_obs"] = min(summary["throttle_min_obs"], thr)
        summary["throttle_max_obs"] = max(summary["throttle_max_obs"], thr)
        summary["rpm_max_obs"] = max(summary["rpm_max_obs"], rpm)
        summary["brake_max_obs"] = max(summary["brake_max_obs"], brk)
        summary["accel_min_mps2"] = min(summary["accel_min_mps2"], a)
        summary["accel_max_mps2"] = max(summary["accel_max_mps2"], a)

        # Subsample 1 in 5 updates (20 Hz) for memory-compact percentile statistics.
        sample_i += 1
        if sample_i % 5 != 0:
            continue
        bl = BIN_LABELS[_bin_idx(v)]
        rows[bl]["throttle"].append(thr)
        rows[bl]["rpm"].append(rpm)
        if brk_act or brk > 0:
            rows[bl]["brake_active"].append(brk)
            rows[bl]["accel_on_brake"].append(a)
        else:
            rows[bl]["brake_off"].append(brk)
        if thr > CarControllerParams.THROTTLE_INACTIVE + 20:
            rows[bl]["accel_on_gas"].append(a)

    return summary, rows


def _pct(arr, q):
    return round(float(np.percentile(arr, q)), 2) if arr else None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--public-corpus", type=Path, default=ADV / "cache/forester_public")
    p.add_argument("--out", type=Path, default=ADV / "../../outputs/Drive-Lab/results/forester")
    p.add_argument("--jobs", type=int, default=4)
    args = p.parse_args()

    t0 = time.time()
    entries = files(args.public_corpus)
    with ProcessPoolExecutor(args.jobs) as pool:
        results = list(pool.map(_analyze_segment, entries))

    merged = {b: {"throttle": [], "rpm": [], "brake_active": [], "accel_on_gas": [], "accel_on_brake": []} for b in BIN_LABELS}
    totals = {
        "segments": len(results),
        "valid_updates": 0,
        "cruise_enabled_updates": 0,
        "brake_active_updates": 0,
        "cruise_hold_updates": 0,
        "aeb_nonzero_updates": 0,
        "fcw_updates": 0,
        "pcb_off_updates": 0,
        "throttle_min_obs": 99999,
        "throttle_max_obs": 0,
        "rpm_max_obs": 0,
        "brake_max_obs": 0,
        "aeb_status_vals": {},
    }
    for sm, rows in results:
        for k in (
            "valid_updates",
            "cruise_enabled_updates",
            "brake_active_updates",
            "cruise_hold_updates",
            "aeb_nonzero_updates",
            "fcw_updates",
            "pcb_off_updates",
        ):
            totals[k] += sm[k]
        totals["throttle_min_obs"] = min(totals["throttle_min_obs"], sm["throttle_min_obs"])
        totals["throttle_max_obs"] = max(totals["throttle_max_obs"], sm["throttle_max_obs"])
        totals["rpm_max_obs"] = max(totals["rpm_max_obs"], sm["rpm_max_obs"])
        totals["brake_max_obs"] = max(totals["brake_max_obs"], sm["brake_max_obs"])
        for ak, av in sm["aeb_status_vals"].items():
            totals["aeb_status_vals"][ak] = totals["aeb_status_vals"].get(ak, 0) + av
        for b in BIN_LABELS:
            for k in merged[b]:
                merged[b][k].extend(rows[b][k])

    bins_report = {}
    for b, (lo, hi) in zip(BIN_LABELS, SPEED_BINS, strict=True):
        d = merged[b]
        p99_thr = _pct(d["throttle"], 99)
        p99_rpm = _pct(d["rpm"], 99)
        p99_brk = _pct(d["brake_active"], 99)
        bins_report[b] = {
            "range_mps": [lo, hi],
            "samples_20hz": len(d["throttle"]),
            "brake_active_samples": len(d["brake_active"]),
            "throttle_p50": _pct(d["throttle"], 50),
            "throttle_p95": _pct(d["throttle"], 95),
            "throttle_p99": p99_thr,
            "throttle_max": int(max(d["throttle"])) if d["throttle"] else None,
            "rpm_p95": _pct(d["rpm"], 95),
            "rpm_p99": p99_rpm,
            "rpm_max": int(max(d["rpm"])) if d["rpm"] else None,
            "brake_p95": _pct(d["brake_active"], 95),
            "brake_p99": p99_brk,
            "brake_max": int(max(d["brake_active"])) if d["brake_active"] else None,
            "accel_gas_p95_mps2": _pct(d["accel_on_gas"], 95),
            "accel_brake_p05_mps2": _pct(d["accel_on_brake"], 5),
        }

    report = {
        "totals": totals,
        "static_opendbc_constants": {
            "THROTTLE_MIN": CarControllerParams.THROTTLE_MIN,
            "THROTTLE_INACTIVE": CarControllerParams.THROTTLE_INACTIVE,
            "THROTTLE_MAX": CarControllerParams.THROTTLE_MAX,
            "RPM_MAX": CarControllerParams.RPM_MAX,
            "BRAKE_MAX": CarControllerParams.BRAKE_MAX,
        },
        "speed_bins": bins_report,
        "command_limits": None,
        "factory_protections": "Unchanged. The reader has no vehicle transport or command interface.",
        "evidence_status": "Observed values cannot establish safe command bounds or emergency-braking coexistence.",
        "elapsed_s": round(time.time() - t0, 2),
    }

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "longitudinal-study.json").write_text(json.dumps(report, indent=2) + "\n")

    lines = [
        "# 2023 Subaru Forester Sport Longitudinal & AEB Observations",
        "",
        "Empirical passive replay across all **50 public 2023 Forester Sport segments** (`commaCarSegments`, 1 vehicle, `noOutput`).",
        f"- Valid CAN updates: `{totals['valid_updates']:,}` (`{totals['cruise_enabled_updates']:,}` ACC active, `{totals['brake_active_updates']:,}` braking, `{totals['cruise_hold_updates']:,}` hold)",
        f"- Observed global ranges: `Cruise_Throttle` `{totals['throttle_min_obs']}..{totals['throttle_max_obs']}` (static `808..3400`, inactive `1818`), `Cruise_RPM` max `{totals['rpm_max_obs']}` (static max `3600`), `Brake_Pressure` max `{totals['brake_max_obs']}` (static max `600`).",
        f"- `AEB_Status` values seen: `{totals['aeb_status_vals']}` | `FCW` updates: `{totals['fcw_updates']}` | `PCB_Off` updates: `{totals['pcb_off_updates']}`.",
        "",
        "## Observed values during cruise (`v_ego` m/s)",
        "",
        "| Speed Bin | 20 Hz Samples | Gas p95 / p99 / max | RPM p95 / p99 / max | Brake Active n | Brake p95 / p99 / max | Gas a p95 | Brake a p05 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for b, v in bins_report.items():
        lines.append(
            f"| `{b}` m/s | {v['samples_20hz']} | {v['throttle_p95']} / {v['throttle_p99']} / {v['throttle_max']} | "
            f"{v['rpm_p95']} / {v['rpm_p99']} / {v['rpm_max']} | {v['brake_active_samples']} | "
            f"{v['brake_p95']} / {v['brake_p99']} / {v['brake_max']} | {v['accel_gas_p95_mps2']} m/s² | {v['accel_brake_p05_mps2']} m/s² |"
        )
    lines += [
        "",
        "## Interpretation",
        "",
        report["evidence_status"],
        "Empty speed bins stay unmeasured. No replacement limits have been inferred. The offline replay leaves factory protections unchanged.",
        "",
        "The recorder configuration, recorded interface mode and software replay are separate evidence. See the companion passive audit.",
    ]
    (args.out / "longitudinal-study.md").write_text("\n".join(lines) + "\n")
    print(f"Wrote {args.out / 'longitudinal-study.json'} and .md in {report['elapsed_s']}s")


if __name__ == "__main__":
    main()
