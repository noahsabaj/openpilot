"""Render reproducible evidence reports from the frozen local artifacts. No training or changes to seals."""

from __future__ import annotations

import hashlib
import json
import shutil
import tarfile
from pathlib import Path

from e2e_planner.causal import checksum

from .aggregate import read

ROOT = Path(__file__).absolute().parents[1]
RUN = ROOT / "experiments/run"
RESULTS = ROOT / "../../outputs/Drive-Lab/results"


def write(p, lines):
    p.write_text("\n".join(lines) + "\n")


def write_passive():
    out = RESULTS / "forester"
    src = RUN / "passive-v2.json"
    data = read(src)
    interface = read(RUN / "cereal.json")
    audit = read(out / "public-audit-report.json")
    cruise = read(out / "longitudinal-study.json")
    counts = data["updates"]
    if not (
        data["recorded_interface_modes"] == audit["runtime_state_samples"] == interface["safety_states"]
        and counts["valid"] == audit["counts"]["valid"] == cruise["totals"]["valid_updates"]
        and interface["counts"]["controls_allowed"] == data["controls_allowed_samples"] == data["transmitted_frames"] == 0
        and interface["recorded_configurations"] == {"noOutput": data["recorded_no_output_configs"]}
        and counts["updates"] == interface["counts"]["can_updates"]
        and cruise["command_limits"] is None
        and not audit["physical_isolation_verified"]
    ):
        raise ValueError("incompatible public evidence")
    shutil.copyfile(src, out / "passive-corpus.json")
    shutil.copyfile(RUN / "cereal.json", out / "cereal-crosscheck.json")
    hw = data["hardware"]
    ref = hw["references"]
    pair = hw["signature_matches_documented_pair"]
    lines = [
        "# What the Forester logs establish",
        "",
        "The reference data comes from one other U.S. 2023 Forester Sport. The installed camera, processor, RAM and available FPGA resources in an individual car remain unverified.",
        "",
        "## Evidence from the public recording",
        "",
        "| Observation | Finding |",
        "|---|---|",
        f"| Corpus | {data['segments']} segments on 19 routes, {data['duration_s'] / 60:.2f} minutes |",
        f"| Replay | {counts['valid']:,} valid CAN updates out of {counts['updates']:,}. All {counts['invalid_warmup']} rejected updates were during startup. |",
        f"| Relative time | {data['relative_trace_samples']:,} samples in 50 ms bins. Longest gap between CAN updates was {data['max_can_gap_ms']:.3f} ms. |",
        f"| Recorded configuration | {data['recorded_no_output_configs']} passive configurations specified `noOutput`. |",
        f"| Recorded interface status | {data['recorded_interface_modes']['elm327']:,} samples reported `elm327`. Zero reported controls allowed. |",
        f"| Camera response | `{data['camera_signatures'][0]}` on the reference vehicle. |",
        f"| Cruise and warnings | {counts['cruise']:,} cruise-active updates, {counts['fcw']} forward collision warning updates with {data['observed_rising_edges']['fcw']} rising edge, {counts['aeb']} active emergency braking updates. |",
        "| Offline program | The passive interface has no vehicle transport. It sent zero frames. |",
        "",
        "The replay and a separate full-cereal reader agree on configuration, runtime mode and update counts. The recorded status alone cannot verify wiring, relay behavior or how the vehicle responds to commands. No factory feature was changed.",
        "",
        "## Hardware identification",
        "",
        f"The response contains byte sequences matching control software `{pair['control']}` and recognition software `{pair['recognition']}`. "
        f"[Subaru lists the pair in its 2022 bulletin]({ref['software_pair']}) and [identifies the control release for 2022–23 Foresters]({ref['applicability']}). "
        "This comparison cannot establish the physical revision or update eligibility.",
        "",
        f"[AMD describes the Zynq UltraScale+ XA family in EyeSight]({ref['processor_family']}). "
        f"[TechInsights identifies XAZU5EV in one SVS350 teardown]({ref['sample_teardown']}). "
        "The software response cannot prove the recorded vehicle or the owner’s car uses the sampled board.",
        "",
        "| Missing evidence | What could establish it |",
        "|---|---|",
        "| Exact assembly | An existing service sheet or invoice showing the stereo-camera part number |",
        "| Processor and installed memory | Board documentation or a teardown tied to the same revision |",
        "| Available programmable logic | Design utilization, memory bandwidth and timing reports for that firmware build |",
        "| Raw rear, bumper or side video | Verified camera interface documentation and time-aligned recorded images |",
        "",
        "## What remains unresolved",
        "",
        f"Both bus labels contain the camera message. {audit['bus_isolation']['exact_mirrors']:,} main-bus payloads equal the most recent camera-bus payload within 25 ms. "
        "Physical isolation, low-speed steering response, the meaning of the two-bit field and interaction with factory emergency braking remain unresolved. "
        "An absence of recorded requests or interventions cannot establish support or limits.",
        "",
        "The local reader accepts an existing passive Sport recording via `--forester-rlog`. Its optional service-sheet input accepts only the assembly, control version and recognition version. "
        "Do not put a VIN, serial number or free text in that file. The camera response and relative trace remain on this machine.",
        "",
        "[Detailed counters](passive-corpus.json) · [Independent cross-check](cereal-crosscheck.json) · [CAN audit](public-audit-report.md) · [Cruise observations](longitudinal-study.md)",
        "",
        "[Pinned public source](https://huggingface.co/datasets/commaai/commaCarSegments/tree/edb6480d0e0b5775fde7150c01bcdd5b78d0ad32)",
    ]
    write(out / "hardware.md", lines)


def depth_report():
    root = RUN / "depth"
    out = RESULTS / "surround/depth"
    out.mkdir(parents=True, exist_ok=True)
    for name in ("frozen", "test_continuous", "test_sparse", "dev_continuous", "dev_sparse"):
        shutil.copyfile(root / (name + ".json"), out / (name + ".json"))
    c = read(out / "test_continuous.json")
    sparse = read(out / "test_sparse.json")
    if c["logs"] != 20 or c["counts"]["sweeps"] != 500 or sparse["counts"]["sweeps"] != 120:
        raise ValueError("incomplete depth run")
    rows = c["metrics"]
    gap = rows["gap_only"]
    lines = [
        "# Seven-camera localization on held-out recordings",
        "",
        "The test includes 20 previously unused Argoverse 2 validation recordings. Each contributes a 25-frame sequence at 10 Hz and a separate six-frame sampling. "
        "Both analyses use the same recordings. Their denominators should stay separate.",
        "",
        "The detector was fixed before scoring. The new method combines a ground-contact ray, apparent height, a class-size prior and a vehicle center correction. "
        "It combines overlapping views using position uncertainty and tracks objects in world coordinates using only available host motion.",
        "",
        "## Continuous windows",
        "",
        "| Method | Matched labels | Recall | Matched estimates | Median error | 90th percentile |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, title in [
        ("flat", "Original ground projection"),
        ("corrected_plane", "Calibrated ground only"),
        ("forward_depth", "Three forward cameras with depth"),
        ("depth", "Seven cameras with depth"),
        ("tracked", "All tracks including new detections"),
        ("confirmed", "Confirmed tracks, two or more hits"),
        ("quality", "Confirmed, confidence and range filtered"),
        ("blackout", "Two simulated three-frame outages per log"),
    ]:
        d = rows[key]
        lines.append(
            f"| {title} | {d['matched']:,} / {d['observations']:,} | {d['recall_pct']:.1f}% | {d['matched_predictions_pct']:.1f}% | {d['median_m']:.2f} m | {d['p90_m']:.2f} m |"
        )
    lines.extend(
        [
            "",
            "A match requires the same class and a one-to-one assignment within 4 m for a vehicle or 2.5 m for a person. "
            "Eligible labels are 3–35 m away with at least five lidar points. Cases can include visual occlusion. Median errors include only matched estimates. "
            "The matched fraction of predictions includes out-of-range estimates and objects outside the label filter, so it cannot measure the true false-positive rate.",
            "",
            "The quality filter uses confirmed tracks, confidence at least 0.45, estimated uncertainty at most 2.5 m and a 3–35 m estimated range. It trades recall for fewer unmatched estimates.",
            "",
            "## Differences in recall",
            "",
            "| Paired methods | Difference in points | 95% interval |",
            "|---|---:|---:|",
        ]
    )
    for pair, title in [
        ("depth_minus_flat", "Depth vs original"),
        ("depth_minus_corrected_plane", "Depth vs corrected ground"),
        ("depth_minus_forward_depth", "Seven vs three cameras with depth"),
        ("tracked_minus_depth", "Tracking vs current frame"),
        ("gap_only_minus_intact_on_gap", "On dropped frames vs intact replay"),
    ]:
        d = c["paired"][pair]
        lo, hi = d["paired_record_95pp"]
        lines.append(f"| {title} | {d['delta_recall_pp']:+.2f} | {lo:+.2f} to {hi:+.2f} |")
    s = sparse["metrics"]
    lines.extend(
        [
            "",
            "Intervals resample whole recordings 10,000 times. No single-frame independence assumption is needed. "
            "A −0.34 m ground level was estimated on development records only. The old method assumed zero. Reference annotations are read after prediction.",
            "",
            "## Timing and difficult cases",
            "",
            f"The maximum camera spread was {c['max_camera_skew_ms']:.2f} ms. Each observation was available by the last exposure in its group. The maximum difference from its annotation time was {c['max_annotation_skew_ms']:.2f} ms.",
            "",
            f"During the 120 withheld groups the tracker matched {gap['matched']:,} of {gap['observations']:,} labels ({gap['recall_pct']:.1f}%). "
            "These are estimates carried forward during brief outages. A nearer silhouette marks a possible occlusion. Tracks expire after 0.25 s for unconfirmed detections, 0.55 s for ordinary misses and 0.85 s for plausible occlusions.",
            "",
            f"Pedestrian recall was {rows['tracked_person']['recall_pct']:.1f}% with tracking. Vehicle recall was {rows['tracked_vehicle']['recall_pct']:.1f}%. "
            f"The tracker changed identity {rows['tracked']['id_switches']} times across {rows['tracked']['consecutive_pairs']:,} adjacent matched label pairs. "
            f"Of matched tracks, {rows['tracked']['matched_within_2sigma_pct']:.1f}% fell within twice the estimated position uncertainty. This conditional check does not certify uncertainty for missed objects.",
            "",
            "## Sparse sampling",
            "",
            f"On 120 widely spaced groups, seven-camera depth matched {s['depth']['matched']:,}/{s['depth']['observations']:,} labels ({s['depth']['recall_pct']:.1f}%) versus {s['flat']['recall_pct']:.1f}% for the original projection. Tracking across two-second gaps was excluded.",
            "",
            "The recorded study uses full-view detections. The simulator uses the same detector on a lower-resolution mosaic with a forward crop. The two tests answer different questions.",
            "",
            "[Frozen source hashes](frozen.json) · [Continuous metrics](test_continuous.json) · [Sparse metrics](test_sparse.json)",
            "",
            "Derived research measurements based on [Argoverse 2](https://www.argoverse.org/about.html) by Argo AI, LLC. Noncommercial use under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).",
        ]
    )
    write(out / "report.md", lines)


def original():
    summary = read(RUN / "seals.json")
    recorded = read(RESULTS / "shadow/causal-verification.json")
    dest = RESULTS / "provenance"
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(RUN / "seals.json", dest / "receipts.json")
    shutil.copyfile(ROOT / "study/probe_v2/motion_past.json", dest / "motion.json")
    shutil.copyfile(RUN / "highway.json", dest / "highway-ablation.json")
    orig = ROOT / "experiments/original-40d8b59"
    with tarfile.open(orig / "source.tar.gz") as source:
        packed = {m.name: hashlib.file_digest(source.extractfile(m), "sha256").hexdigest() for m in source if m.isfile()}
    count = 0
    for row in (orig / "SHA256SUMS").read_text().splitlines():
        sha, name = row.split("  ", 1)
        if (packed.get(name) or checksum(orig / name)) != sha:
            raise ValueError("original snapshot changed")
        count += 1
    checkpoints = {str(p.name): checksum(p) for p in (orig / "e2e_planner").glob("*.pt")}
    if not all(checksum(ROOT / "e2e_planner" / p) == sha for p, sha in checkpoints.items()):
        raise ValueError("old weights changed")
    meta = dict(
        files=count,
        sha256_manifest=checksum(orig / "SHA256SUMS"),
        checkpoints=checkpoints,
        preserved_reference="40d8b59ad722b32a7d89f67bd1d063cf91c44111",
        seals=summary,
        causality=recorded,
    )
    (dest / "snapshot.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(
        "verified snapshot",
        count,
        "files,",
        len(checkpoints),
        "original checkpoints and",
        sum(x["cases"] for x in summary.values()),
        "sealed inputs",
    )


if __name__ == "__main__":
    write_passive()
    depth_report()
    original()
