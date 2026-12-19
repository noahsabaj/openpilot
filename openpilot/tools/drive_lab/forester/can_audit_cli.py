"""One-command Passive 2023 Subaru Forester Sport CAN Audit CLI.

Observes available hardware evidence from a `.rlog`/`.rlog.zst`/`.rlog.bz2`
recording or the 50-segment public corpus — zero VIN retention, zero uploads, zero actuation.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ADV = Path(__file__).resolve().parents[1]
from .corpus import files, packets
from .passive import validated, local_path

LOW_SPEED_MPS = 39.0 * 0.44704  # 17.43456 m/s (39 mph Subaru EyeSight threshold)


def _audit_one(arg):
    seg_idx, path, is_corpus = arg
    ci, lr, meta = validated(path, public=is_corpus)
    c = Counter()
    set3_table = Counter()
    low_speed_lkas = Counter()
    angles = []
    rates = []
    lat_accels = []
    bus0_124_samples = 0
    bus2_124_samples = 0
    exact_mirrors = 0
    last_bus2_124 = None
    last_bus2_time = None
    last_set3 = None
    last_raw_req = None
    prev_ang = None
    prev_t = None
    sample_i = 0

    for t, frames in packets(lr):
        for addr, dat, bus in frames:
            if addr == 0x124:
                if bus == 2:
                    bus2_124_samples += 1
                    last_bus2_124 = dat
                    last_bus2_time = t
                    last_set3 = (dat[7] >> 4) & 0x3
                    last_raw_req = int(bool(dat[1] & 0x10))
                elif bus == 0:
                    bus0_124_samples += 1
                    if last_bus2_124 == dat and last_bus2_time is not None and t - last_bus2_time <= 25_000_000:
                        exact_mirrors += 1
        state = ci.update([(t, frames)])
        if not state.canValid:
            continue
        c["valid"] += 1
        v = float(state.vEgo)
        ang = float(state.steeringAngleDeg)
        lkas = int(bool(state.stockLkas))
        cruise = int(bool(state.cruiseState.enabled))
        fault = int(bool(state.steerFaultPermanent or state.steerFaultTemporary or state.accFaulted))
        if last_set3 is not None:
            set3_table[f"req={last_raw_req},cruise={cruise},fault={fault},set3={last_set3}"] += 1
        if state.standstill or v < 0.2:
            low_speed_lkas[f"standstill_req={lkas}"] += 1
        elif v < LOW_SPEED_MPS:
            low_speed_lkas[f"below39mph_req={lkas}"] += 1
        else:
            low_speed_lkas[f"at_or_above39mph_req={lkas}"] += 1

        if state.stockFcw:
            c["fcw"] += 1
        if state.stockAeb:
            c["aeb"] += 1
        if int(ci.CS.es_brake_msg["Cruise_Activated"]) and not cruise:
            c["brake_cruise_false_pos"] += 1

        if prev_ang is not None and 0.005 <= (t - prev_t) * 1e-9 <= 0.10:
            dt = (t - prev_t) * 1e-9
            rate = abs(ang - prev_ang) / dt
            # Kinematic lateral acceleration estimate (wheelbase=2.67 m, steerRatio=17.0).
            kappa = math.tan(math.radians(ang) / 17.0) / 2.67
            lat_a = abs(v * v * kappa)
            sample_i += 1
            if lkas and sample_i % 5 == 0:
                angles.append(abs(ang))
                rates.append(rate)
                lat_accels.append(lat_a)
        prev_ang, prev_t = ang, t

    return {
        "segment": seg_idx,
        "counts": dict(c),
        "bus0_124": bus0_124_samples,
        "bus2_124": bus2_124_samples,
        "exact_mirrors": exact_mirrors,
        "set3_table": dict(set3_table),
        "hardware": meta,
        "low_speed_lkas": dict(low_speed_lkas),
        "angles": angles,
        "rates": rates,
        "lat_accels": lat_accels,
    }


def _safe_pct(vals, q):
    return round(float(np.percentile(vals, q)), 3) if vals else None


def write_result(path, text, private):
    if private:
        if path.is_symlink() or path.exists():
            raise ValueError("local report already exists")
        with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w") as f:
            f.write(text)
    else:
        path.write_text(text)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--public-corpus", type=Path, default=None)
    p.add_argument("rlogs", nargs="*", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--jobs", type=int, default=4)
    args = p.parse_args()

    private = args.public_corpus is None
    if args.out is None:
        args.out = (ADV / "private" / "forester") if private else ADV / "../../outputs/Drive-Lab/results/forester"
    if private and args.out.resolve().is_relative_to((ADV / "../../outputs/Drive-Lab").resolve()):
        p.error("Save private reports outside the viewer")
    if not 1 <= args.jobs <= 16:
        p.error("Choose between 1 and 16 workers")
    t0 = time.time()
    if args.public_corpus is not None and args.rlogs:
        p.error("Select one data source")
    if args.public_corpus is not None:
        entries = [(i, path, True) for i, path in files(args.public_corpus)]
    elif args.rlogs:
        if len({local_path(x) for x in args.rlogs}) != len(args.rlogs):
            p.error("Duplicate recording")
        entries = [(i, path, False) for i, path in enumerate(args.rlogs)]
    else:
        p.error("Specify --public-corpus <dir> or one or more .rlog/.zst files")

    with ProcessPoolExecutor(min(args.jobs, len(entries))) as pool:
        rows = list(pool.map(_audit_one, entries))

    counts = Counter()
    set3 = Counter()
    low_spd = Counter()
    bus0_total = sum(r["bus0_124"] for r in rows)
    bus2_total = sum(r["bus2_124"] for r in rows)
    mirror_total = sum(r["exact_mirrors"] for r in rows)
    segs_with_bus0_124 = sum(r["bus0_124"] > 0 for r in rows)
    all_ang, all_rate, all_lat = [], [], []
    for r in rows:
        counts.update(r["counts"])
        set3.update(r["set3_table"])
        low_spd.update(r["low_speed_lkas"])
        all_ang.extend(r["angles"])
        all_rate.extend(r["rates"])
        all_lat.extend(r["lat_accels"])

    # Evaluate the 5 explicit hardware readiness gates.
    bus_isolated = segs_with_bus0_124 == 0 and bus2_total > 0
    low_speed_active = low_spd["below39mph_req=1"] > 0
    standstill_active = low_spd["standstill_req=1"] > 0
    set3_unknown_seen = any(k.endswith(("set3=0", "set3=1")) for k in set3)
    set3_req_eq2 = sum(v for k, v in set3.items() if "req=1," in k and k.endswith("set3=2"))

    gates = [
        {
            "gate": "1. 0x124 bus-0 vs bus-2 isolation",
            "status": "UNPROVEN" if bus_isolated else "BLOCKED",
            "evidence": f"bus2_124={bus2_total:,}, bus0_124={bus0_total:,} ({segs_with_bus0_124}/{len(rows)} segs), exact_mirrors={mirror_total:,}",
        },
        {
            "gate": "2. < 39 mph & standstill steering behavior",
            "status": "OBSERVED_SUB39" if low_speed_active else "BLOCKED_NO_DATA",
            "evidence": f"standstill_req1={low_spd['standstill_req=1']:,}, below39_req1={low_spd['below39mph_req=1']:,}, ge39_req1={low_spd['at_or_above39mph_req=1']:,}",
        },
        {
            "gate": "3. SET_3 field semantics",
            "status": "BLOCKED" if (set3_req_eq2 > 0 or set3_unknown_seen) else ("OBSERVED_CONSISTENT" if set3 else "NO_DATA"),
            "evidence": f"req=1 with set3=2: {set3_req_eq2:,}; unexpected set3 in {{0,1}}: {set3_unknown_seen}",
        },
        {
            "gate": "4. Observed factory EyeSight EPS envelope",
            "status": "MEASURED_OFFLINE" if all_ang else "NO_DATA",
            "evidence": f"active_samples_20hz={len(all_ang):,}, p99_abs_angle={_safe_pct(all_ang, 99)} deg, p99_rate={_safe_pct(all_rate, 99)} deg/s, p99_lat_a={_safe_pct(all_lat, 99)} m/s^2",
        },
        {
            "gate": "5. Cruise FCW false-positive & longitudinal/AEB",
            "status": "UNPROVEN",
            "evidence": f"ES_Brake false cruise-on avoided={counts['brake_cruise_false_pos']:,}, fcw={counts['fcw']:,}, aeb={counts['aeb']:,}; AEB coexistence unproven",
        },
    ]

    report = {
        "segments": len(rows),
        "vin_retained": False,
        "replay_safety_model": "noOutput",
        "physical_isolation_verified": False,
        "runtime_state_samples": dict(sum((Counter(r["hardware"]["recorded_interface_modes"]) for r in rows), Counter())),
        "assumptions": "Coincident payloads compare bus 0 to the most recent bus 2 frame within 25 ms. Lateral acceleration uses a kinematic estimate. Each active sample is one of every five updates.",
        "counts": dict(sorted(counts.items())),
        "bus_isolation": {
            "bus0_124_total": bus0_total,
            "bus2_124_total": bus2_total,
            "exact_mirrors": mirror_total,
            "segments_with_bus0_124": segs_with_bus0_124,
            "observed_only_on_camera_bus": bus_isolated,
            "physical_isolation_verified": False,
        },
        "low_speed_lkas": dict(sorted(low_spd.items())),
        "set3_truth_table": dict(sorted(set3.items())),
        "eps_envelope_active": {
            "samples_20hz": len(all_ang),
            "abs_angle_p95_deg": _safe_pct(all_ang, 95),
            "abs_angle_p99_deg": _safe_pct(all_ang, 99),
            "abs_angle_max_deg": round(max(all_ang), 3) if all_ang else None,
            "rate_p95_deg_s": _safe_pct(all_rate, 95),
            "rate_p99_deg_s": _safe_pct(all_rate, 99),
            "rate_max_deg_s": round(max(all_rate), 3) if all_rate else None,
            "lat_accel_p95_mps2": _safe_pct(all_lat, 95),
            "lat_accel_p99_mps2": _safe_pct(all_lat, 99),
            "lat_accel_max_mps2": round(max(all_lat), 3) if all_lat else None,
        },
        "standstill_active": standstill_active,
        "gates": gates,
        "elapsed_s": round(time.time() - t0, 2),
    }

    args.out.mkdir(mode=0o700 if private else 0o755, parents=True, exist_ok=True)
    name = "public-audit-report" if args.public_corpus is not None else "local-audit-report"
    if private and any((args.out / (name + suffix)).exists() for suffix in (".md", ".json")):
        p.error("Local reports already exist. Choose a fresh directory.")
    write_result(args.out / f"{name}.json", json.dumps(report, indent=2, allow_nan=False) + "\n", private)

    lines = [
        "# 2023 Subaru Forester Sport Passive CAN Readiness Audit",
        "",
        f"- Segments audited: `{len(rows)}` (`{counts['valid']:,}` valid updates, VIN retained: `False`)",
        "",
        "The desktop interface uses `noOutput`. Physical isolation has not been verified. Equal payloads compare the main bus to the last camera frame within 25 ms.",
        f"Recorded runtime samples by mode were {report['runtime_state_samples']}. Every sample had controls disabled.",
        "",
        "## Five evidence checks",
        "",
        "| Gate | Status | Evidence |",
        "|---|---|---|",
    ]
    for g in gates:
        lines.append(f"| {g['gate']} | `{g['status']}` | {g['evidence']} |")
    lines += ["", "## `SET_3` Truth Table (`ES_LKAS_ANGLE 0x124`)", "", "| State | Count |", "|---|---:|"]
    for k, v in sorted(set3.items()):
        lines.append(f"| `{k}` | {v:,} |")
    lines += ["", "## Speed-Regime Steering Requests", "", "| Bucket | Count |", "|---|---:|"]
    for k, v in sorted(low_spd.items()):
        lines.append(f"| `{k}` | {v:,} |")
    write_result(args.out / f"{name}.md", "\n".join(lines) + "\n", private)
    print(f"Saved {name} as JSON and Markdown in {report['elapsed_s']}s")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit(
            "Recording or report rejected ("
            + type(exc).__name__
            + "). Check the offline profile, input integrity and output directory."
        ) from None
