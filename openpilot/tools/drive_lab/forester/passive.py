"""Private, local-only 2023 Forester Sport log replay. No vehicle transport or command writer.

The only products are allowlisted aggregate observations, a relative-time trace
and a compatibility report. This module does not require PyTorch or camera access.
"""

from __future__ import annotations

import argparse
import bz2
import io
import json
import math
import os
import struct
import sys
from collections import Counter
from pathlib import Path

import capnp
import numpy as np
import zstandard as zstd
from opendbc.car import structs
from opendbc.car.carlog import carlog
from opendbc.car.subaru.fingerprints import FW_VERSIONS

from .corpus import PLATFORM, files, packets, recording
from .hardware import evidence, read_service

MAX_RAW = 256 * 1024**2
MAX_FILE = 128 * 1024**2
WINDOW_NS = 50_000_000


def require(value, reason):
    if not value:
        raise ValueError(reason)


def local_path(p):
    require(isinstance(p, Path) and not p.is_symlink(), "regular local file required")
    path = p.resolve(strict=True)
    require(path.is_file() and 0 < path.stat().st_size <= MAX_FILE, "invalid file size")
    require(path.suffix.lower() in {".zst", ".bz2", ".rlog", ".qlog"} or path.name == "rlog", "local rlog expected")
    return path


def unpack(path):
    """Bound the expanded data and reject a partial compressed stream."""
    p = local_path(path)
    raw = p.read_bytes()
    if raw.startswith(b"BZh"):
        dec = bz2.BZ2Decompressor()
        data = dec.decompress(raw, max_length=MAX_RAW + 1)
        require(dec.eof and not dec.unused_data, "damaged or multiple compressed members")
    elif raw.startswith(b"\x28\xb5\x2f\xfd"):
        zd = zstd.ZstdDecompressor(max_window_size=MAX_RAW)
        with zd.stream_reader(io.BytesIO(raw), read_across_frames=True) as reader:
            data = reader.read(MAX_RAW + 1)
        require(len(data) <= MAX_RAW, "recording too large")
        # The streaming reader alone can silently accept a truncated final frame.
        remain = raw
        total = 0
        while remain:
            chunk = zd.decompressobj()
            total += len(chunk.decompress(remain))
            require(chunk.eof and total <= MAX_RAW and len(chunk.unused_data) < len(remain), "partial recording")
            remain = chunk.unused_data
        require(total == len(data), "incomplete decompression")
    else:
        require(p.suffix.lower() not in {".zst", ".bz2"}, "unknown compression")
        data = raw
    require(0 < len(data) <= MAX_RAW and len(data) % 8 == 0, "truncated log")
    return data


def firmware(cp):
    """Return only a recognized database signature. Never retain an unknown firmware payload."""
    versions = FW_VERSIONS[PLATFORM]
    allowed = {
        (address, bytes(x))
        for (kind, address, _), rows in versions.items()
        if kind == structs.CarParams.Ecu.fwdCamera
        for x in rows
    }
    # Firmware identification follows the database matcher. Supplemental
    # logging-only responses are not firmware fingerprints.
    cams = {(f.address, bytes(f.fwVersion)) for f in cp.carFw if str(f.ecu) == "fwdCamera" and not f.logging}
    matches = sorted(allowed & cams)
    require(len(cams) == len(matches) == 1, "unknown or ambiguous camera signature")
    return {
        "camera_signature": [x.hex() for _, x in matches],
        "camera_responses": len(cams),
        "ecu_groups": sorted(
            {str(f.ecu) for f in cp.carFw if str(f.ecu) in {"eps", "fwdCamera", "engine", "transmission", "abs"}}
        ),
    }


def validate_framing(data):
    # Validate segment counts and lengths independently of the convenience iterator.
    # A decoder may otherwise accept an incomplete final message.
    offset = 0
    while offset < len(data):
        require(len(data) - offset >= 8, "short message header")
        count = struct.unpack_from("<I", data, offset)[0] + 1
        require(1 <= count <= 512, "invalid message count")
        header = 8 * ((count + 2) // 2)
        require(offset + header <= len(data), "short size table")
        words = sum(struct.unpack_from("<" + str(count) + "I", data, offset + 4))
        require(words > 0 and offset + header + 8 * words <= len(data), "incomplete message")
        offset += header + 8 * words
    require(offset == len(data) and offset > 0, "invalid message framing")


def validated(p, *, public=False):
    from opendbc.car.logreader import capnp_log

    carlog.disabled = True
    raw = unpack(p)
    validate_framing(raw)
    # Preserve capture order. A log sort must not hide a CAN-clock regression.
    entries = []
    for e in capnp_log.Event.read_multiple_bytes(raw):
        # Full rlogs contain services outside opendbc's small Car/Can schema.
        try:
            kind = e.which()
        except capnp.KjException:
            continue
        if kind in ("can", "carParams", "pandaStates", "pandaStateDEPRECATED"):
            entries.append(e)
    require(bool(entries), "empty recording")
    cp_events = [e for e in entries if e.which() == "carParams"]
    require(cp_events and all(m.valid for m in cp_events), "missing or invalid car parameters")
    cp = cp_events[0].carParams

    # Some recordings refresh CarParams. Permit duplicates only for the identical vehicle and firmware,
    # with a passive safety configuration at every occurrence.
    def identity(c):
        return (c.carVin, str(c.carFingerprint), sorted((str(x.ecu), x.address, x.logging, bytes(x.fwVersion)) for x in c.carFw))

    for item in cp_events[1:]:
        active = item.carParams
        require(identity(active) == identity(cp), "inconsistent platform")
        require(
            active.dashcamOnly
            and not active.openpilotLongitudinalControl
            and len(active.safetyConfigs) > 0
            and all(str(x.safetyModel) == "noOutput" for x in active.safetyConfigs),
            "inconsistent passive status",
        )
    require(
        str(cp.carFingerprint) == str(PLATFORM) and cp.dashcamOnly and not cp.openpilotLongitudinalControl,
        "recording is not passive Forester",
    )
    require(len(cp.safetyConfigs) > 0 and all(str(s.safetyModel) == "noOutput" for s in cp.safetyConfigs), "expected noOutput")
    modes = Counter()
    previous = None
    for e in entries:
        kind = e.which()
        if kind == "can":
            require(e.valid and (previous is None or e.logMonoTime > previous), "invalid CAN clock")
            previous = e.logMonoTime
            for frame in e.can:
                if frame.address == 0x124 and frame.src in (0, 2):
                    require(len(frame.dat) == 8, "bad camera frame")
        if kind not in ("pandaStates", "pandaStateDEPRECATED"):
            continue
        require(e.valid, "invalid recorded interface state")
        states = e.pandaStates if kind == "pandaStates" else (e.pandaStateDEPRECATED,)
        for state in states:
            mode = str(state.safetyModel)
            require(not state.controlsAllowed, "recorded controls enabled")
            require(mode in ("silent", "noOutput", "elm327"), "unexpected recorded interface state")
            modes[mode] += 1
    require(modes and previous is not None, "missing interface or CAN evidence")
    # Verify a single immutable byte buffer. No URL, remote fallback or vehicle device is accepted.
    ci, lr = recording(None, corpus=public, events=entries)
    require(
        ci.CP.dashcamOnly
        and not ci.CP.alphaLongitudinalAvailable
        and not ci.CP.openpilotLongitudinalControl
        and len(ci.CP.safetyConfigs) > 0
        and all(str(x.safetyModel) == "noOutput" for x in ci.CP.safetyConfigs),
        "passive build required",
    )
    meta = firmware(cp)
    meta.update(recorded_interface_modes=dict(modes), recorded_no_output_configs=len(cp_events), controls_allowed_samples=0)
    return ci, lr, meta


def process(p, *, public=False, trace=False):
    ci, lr, meta = validated(p, public=public)
    t0 = prev = due = None
    counters = Counter()
    counts = Counter()
    prev_valid = None
    timing = []
    values = []
    rows = []
    for t, frames in packets(lr):
        if t0 is None:
            t0 = t
            due = t
        require(prev is None or t > prev, "CAN timestamp not increasing")
        if prev is not None:
            timing.append(t - prev)
        prev = t
        for addr, dat, bus in frames:
            if addr == 0x124 and bus in (0, 2):
                require(len(dat) == 8, "bad camera packet")
                counters[f"camera_bus_{bus}"] += 1
        state = ci.update([(t, frames)])
        counters["updates"] += 1
        if not state.canValid:
            counters["invalid_warmup" if t - t0 <= 2_000_000_000 else "invalid_later"] += 1
            prev_valid = None
            continue
        counters["valid"] += 1
        v = float(state.vEgo)
        ang = float(state.steeringAngleDeg)
        require(math.isfinite(v) and math.isfinite(ang), "nonfinite observation")
        standstill = bool(state.standstill) or v < 0.2
        cruise = bool(state.cruiseState.enabled)
        steer = bool(state.stockLkas)
        fields = {
            "stock_steer": steer,
            "cruise": cruise,
            "below_39mph_steer": steer and 0.2 <= v < 39 * 0.44704 and not standstill,
            "standstill_steer": steer and standstill,
            "fcw": state.stockFcw,
            "aeb": state.stockAeb,
            "brake_pressed": state.brakePressed,
            "gas_pressed": state.gasPressed,
            "standstill": standstill,
            "driver_override": state.steeringPressed,
            "cruise_braking": cruise and ci.CS.es_brake_msg.get("Brake_Pressure", 0) > 0,
        }
        for k, flag in fields.items():
            counters[k] += int(flag)
            if prev_valid is not None and not prev_valid[k] and flag:
                counts[k] += 1
        prev_valid = fields
        if t >= due:
            due = t0 + ((t - t0) // WINDOW_NS + 1) * WINDOW_NS
            values.append((v, ang))
            if trace:
                rows.append(
                    {
                        "elapsed_ms": int((t - t0) // 1_000_000),
                        "speed_mps": round(v, 3),
                        "steer_deg": round(ang, 3),
                        "stock_steer": steer,
                        "cruise": cruise,
                        "brake": bool(state.brakePressed),
                        "fcw": bool(state.stockFcw),
                        "aeb": bool(state.stockAeb),
                    }
                )
    require(counters["valid"] > 0 and len(values) > 0 and len(timing) > 0, "no usable CAN samples")
    values = np.asarray(values)
    return {
        "profile": "Forester Sport US 2023",
        "source": "public reference" if public else "local recording",
        "control": "noOutput",
        "transmitted_frames": 0,
        "vision": "No visual inference from CAN alone",
        "duration_s": round((prev - t0) / 1e9, 3),
        "sample_count": len(values),
        "updates": dict(counters),
        "rising_edges": dict(counts),
        "max_can_gap_ms": round(max(timing) / 1e6, 3),
        "can_gaps_over_100ms": sum(int(g > 100_000_000) for g in timing),
        "speed_max_mps": round(float(values[:, 0].max()), 3),
        "abs_steer_max_deg": round(float(np.abs(values[:, 1]).max()), 3),
        "hardware": meta,
        "trace": rows,
    }


def aggregate(items, service=None):
    require(bool(items), "empty set")
    require(len({row["source"] for row in items}) == 1, "mixed input origin")
    require(all(row["control"] == "noOutput" and not row["transmitted_frames"] for row in items), "invalid passive status")
    signatures = sorted({v for x in items for v in x["hardware"]["camera_signature"]})
    c = Counter()
    events = Counter()
    modes = Counter()
    for item in items:
        c.update(item["updates"])
        events.update(item["rising_edges"])
        modes.update(item["hardware"]["recorded_interface_modes"])
    return {
        "segments": len(items),
        "duration_s": round(sum(r["duration_s"] for r in items), 2),
        "control": "noOutput",
        "transmitted_frames": 0,
        "profile": "Forester Sport US 2023",
        "source": items[0]["source"],
        "updates": dict(c),
        "observed_rising_edges": dict(events),
        "relative_trace_samples": sum(x["sample_count"] for x in items),
        "max_can_gap_ms": max(x["max_can_gap_ms"] for x in items),
        "can_gaps_over_100ms": sum(x["can_gaps_over_100ms"] for x in items),
        "recorded_interface_modes": dict(modes),
        "recorded_no_output_configs": sum(i["hardware"]["recorded_no_output_configs"] for i in items),
        "controls_allowed_samples": 0,
        "transmission_scope": "The offline reader has no vehicle transport. Interface states describe the recording.",
        "ecu_groups": sorted({e for i in items for e in i["hardware"]["ecu_groups"]}),
        "camera_signatures": signatures,
        "hardware": evidence(signatures, service),
        "bus_evidence": "Both bus labels observed. Physical isolation unresolved."
        if c["camera_bus_0"] and c["camera_bus_2"]
        else "Insufficient evidence to establish isolation.",
        "limitations": [
            "A single controller signature cannot establish the exact processor, RAM or free FPGA capacity.",
            "Observed steering angles are not actuator limits. These logs cannot qualify steering, braking or emergency brake coexistence.",
            "No synchronized road images were supplied for vehicle-specific visual inference.",
        ],
    }


def write_report(out, payload):
    encoded = json.dumps(payload, allow_nan=False, indent=2) + "\n"
    if out is None:
        print(encoded, end="")
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    require(not out.exists() and not out.is_symlink(), "output already exists")
    with os.fdopen(os.open(out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as stream:
        stream.write(encoded)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sources = p.add_mutually_exclusive_group(required=True)
    sources.add_argument("--forester-rlog", type=Path, action="append")
    sources.add_argument("--public-corpus", type=Path)
    p.add_argument(
        "--service-report", type=Path, help="Optional local JSON containing only assembly, control and recognition service fields"
    )
    p.add_argument("--trace", action="store_true")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    try:
        public = bool(args.public_corpus)
        if args.out and (not public or args.trace):
            viewer = (Path(__file__).resolve().parents[1] / "../../outputs/Drive-Lab").resolve()
            require(not args.out.resolve().is_relative_to(viewer), "save traces and private data outside the browser viewer")
        require(not (public and args.service_report), "service sheet must be paired with a local recording")
        service = read_service(args.service_report) if args.service_report else None
        inputs = [r for _, r in files(args.public_corpus)] if public else args.forester_rlog
        require(len({local_path(x) for x in inputs}) == len(inputs), "duplicate recording")
        items = []
        for k, source in enumerate(inputs):
            items.append(process(source, public=public, trace=args.trace))
            if public and (k + 1) % 10 == 0:
                print(k + 1, "reference segments verified", flush=True, file=sys.stderr)
        summary = aggregate(items, service)
        if args.trace:
            summary["segments_data"] = items
        write_report(args.out, summary)
    except Exception as exc:
        # Omit paths, identifiers, payloads and decoder details even on a malformed recording.
        p.exit(
            2,
            "Input rejected or unable to save the local report ("
            + type(exc).__name__
            + "). Check format, passive platform, timestamps and output path.\n",
        )


if __name__ == "__main__":
    main()
