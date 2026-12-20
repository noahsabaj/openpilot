"""Produce the local study guide from completed evidence. Never substitute preview results."""

from pathlib import Path

from .aggregate import LABELS, TITLES, read, require
from .selection_report import outcome

LAB = Path("../../outputs/Drive-Lab")
R = LAB / "results"


def main():
    results = read(R / "sim/holdout/results.json")
    old = read(R / "sim/legacy/results.json")
    require(results["split"] == "test" and results["cases"] == 140 and results["episodes"] == 560, "incomplete benchmark")
    sim = results["overall"]
    seven = sim["seven"]
    ref = sim["sim"]
    pairs = results["pairs"]
    delta = pairs["seven_minus_sim"]
    lo, hi = delta["paired_95pp"]
    timeline = read(R / "sim/training.json")
    road = read(R / "provenance/additional-forecasts.json")
    new = road["metrics"]
    motion = read(R / "shadow/causal-verification.json")
    vehicle = read(R / "forester/passive-corpus.json")
    depth = read(R / "surround/depth/test_continuous.json")["metrics"]
    angles = read(R / "surround/depth/sectors.json")["sectors"]
    counts = read(R / "provenance/checks.json")
    captures = read(R / "provenance/snapshot.json")
    worst = min(results["by_family"], key=lambda k: results["by_family"][k]["seven"]["pass_pct"])
    group = results["by_family"][worst]["seven"]
    lines = [
        "# Drive Lab · Seven-camera study",
        "",
        "Open **Open Camera Study.command** on the Mac or [open the interactive report](results/review/index.html). "
        "The original [Drive Lab](index.html) still contains the earlier forecasts, comparison tables and videos.",
        "",
        "## Main finding",
        "",
        f"The selected policy passed **{seven['full_pass']} of 140** previously unseen simulated scenarios with seven-camera tracking. "
        f"With simulator-supplied tracks it passed **{ref['full_pass']} of 140**. The difference was **{delta['delta_pp']:+.1f} percentage points** "
        f"with a paired 95% interval from {lo:+.1f} to {hi:+.1f} points. "
        f"The camera run recorded **{seven['collision']} collisions**, {seven['red_light_run']} red crossings, {seven['stop_sign_miss']} missed stops and {seven['timeout']} timeouts.",
        "",
        "All four inputs used the same neural checkpoint, route information, required stops and host odometry. "
        "The camera policies cannot read actor positions from the simulator. A camera update runs on every fourth simulation tick. "
        "The simulated clock does not include inference delays. Rain and haze are synthetic image effects.",
        "",
        "| Input | Passes | Collisions | Mean progress |",
        "|---|---:|---:|---:|",
    ]
    for arm in ("sim", "front", "forward", "seven"):
        c = sim[arm]
        lines.append(f"| {TITLES[arm]} | {c['full_pass']}/{c['n']} | {c['collision']} | {c['mean_completion_pct']:.1f}% |")
    lines += [
        "",
        f"Seven cameras gained {delta['more_passes']} cases and lost {delta['fewer_passes']} relative to simulator tracks. "
        f"The corresponding difference versus three forward views was {pairs['seven_minus_forward']['delta_pp']:+.1f} points. "
        "The comparison changes the tracker and measurement errors as well as the object source. It does not establish vehicle safety.",
        "",
        f"The lowest seven-camera completion count was {group['full_pass']}/{group['n']} on {LABELS[worst].lower()}. "
        "Use the case matrix to replay speed histories, including failures. Videos cover the first registered case from each family.",
        "",
        "[Full simulation results](results/sim/holdout/report.md) · [Episode table](results/sim/holdout/episodes.csv) · [Protocol](results/sim/holdout/design.json)",
        "",
        "## What changed",
        "",
        "### 1. Checkpoints and causal prediction",
        "",
        f"The original backup contains {captures['files']} files, including {len(captures['checkpoints'])} checkpoints. All 125 recorded forecast inputs were checked against their original hashes. "
        f"Replacing every future path twice in memory changed all {motion['flipped_outcomes']} outcome labels and zero predictions or ranking fields. "
        f"Camera replay also excluded {motion['ring_views_after_decision_rejected']} views captured after their decision time.",
        "",
        f"On the separate recording check, {road['seal']['n']} of {road['total']} cases met timing and calibration requirements. "
        f"Mean five-point error was {new['Springbok']['mean']:.3f} m for Springbok, {new['Scarab']['mean']:.3f} m for Scarab and "
        f"{new['Support-limited correction']['mean']:.3f} m for the exploratory residual correction. No simulation weights were selected from these scores.",
        "",
        "[Forecast audit](results/provenance/forecast-audit.md) · [New recordings](results/provenance/additional-forecasts.md) · [Motion check](results/shadow/causal-verification.json)",
        "",
        "### 2. Leads on curves",
        "",
        "Track positions and velocities are projected onto the planned route. The planner receives distance along the road, signed lateral offset, closing speed, crossing risk and uncertainty. "
        "Changing the geometry alone did not resolve the older H01 collision. These known cases are development checks.",
        "",
        "| Highway case | Simulator positions | Seven-camera tracks |",
        "|---|---|",
    ]
    for sid in ("H00", "H01"):
        lines.append(
            "| "
            + sid
            + " | "
            + " | ".join(outcome(next(x for x in old["rows"][a] if x["scenario_id"] == sid)) for a in ("sim", "seven"))
            + " |"
        )
    lines += [
        "",
        "[Earlier highway comparisons and selection](results/sim/selection.md) · [All 25 previous cases](results/sim/legacy/report.md)",
        "",
        "### 3–4. Unseen simulation and camera replacement",
        "",
        f"Four successive models learned from 119 training scenarios. A separate camera candidate used 40 more. Selection used 21 development cases followed by 28 disjoint qualification cases. "
        f"The selected file was `{results['checkpoint']}` ({timeline['qualification']['chosen']} candidate). It was locked before the test design was generated.",
        "",
        f"The median of episode medians was {seven['policy_median_of_medians_ms']:.1f} ms for the planner and {seven['perception_median_of_medians_ms']:.1f} ms per seven-camera update on this Mac. "
        "These timings exclude rendering and cannot establish real-time operation on vehicle hardware.",
        "",
        "### 5. Recorded surround perception",
        "",
        f"On 500 groups from 20 other recordings, the original method matched {depth['flat']['recall_pct']:.1f}% of eligible observations. "
        f"Depth plus tracking matched {depth['tracked']['recall_pct']:.1f}%, or {depth['confirmed']['recall_pct']:.1f}% requiring two observations per track. "
        f"Matched median error changed from {depth['flat']['median_m']:.2f} m to {depth['tracked']['median_m']:.2f} m. "
        f"The fraction of predictions matched to an eligible label changed from {depth['flat']['matched_predictions_pct']:.1f}% to {depth['tracked']['matched_predictions_pct']:.1f}%. "
        f"Pedestrian recall was {depth['tracked_person']['recall_pct']:.1f}%.",
        "",
        f"Three forward cameras matched {angles['near_side']['forward_three']} of {angles['near_side']['n']} nearby side observations before tracking. Adding the rear pair raised this to {angles['near_side']['forward_plus_rear']}. "
        f"All seven views matched {angles['near_side']['all_seven']}. These counts include repeated observations of the same objects.",
        "",
        "[Uncertainty, missed frames and matching](results/surround/depth/report.md) · [Coverage by direction](results/surround/depth/sectors.md)",
        "",
        "### 6. Passive Forester analysis",
        "",
        f"The public corpus covers one other 2023 U.S. Forester Sport, with {vehicle['updates']['valid']:,} valid updates. "
        f"The recorded parameters specified `noOutput` {vehicle['recorded_no_output_configs']} times. "
        f"All {vehicle['recorded_interface_modes']['elm327']:,} runtime samples were `elm327` with controls disabled. Replay sent no commands. "
        "The data cannot identify your installed processor, RAM, spare FPGA capacity or live camera access. Factory safety behavior remains unmodified and unverified in this study.",
        "",
        "[Vehicle findings and sources](results/forester/hardware.md) · [Passive audit](results/forester/public-audit-report.md) · [Cruise data](results/forester/longitudinal-study.md)",
        "",
        "## Reproduction",
        "",
        f"The software checks recorded {counts['passed']} passes and {counts['skipped']} skips with no failures. The skipped checks were in host safety tests. "
        "The private model kit is outside the local website. Raw owner recordings are excluded from both the kit and the repository.",
        "",
        "[Research source and commands](https://github.com/noahsabaj/openpilot/tree/research/offline-trajectory-lab/openpilot/tools/drive_lab) · [Integrity checks](results/provenance/release.json) · [Third-party credits](results/sources.txt)",
        "",
        "Argoverse 2 imagery and derived measurements are from Argo AI, LLC under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). This is a noncommercial offline research project.",
    ]
    (LAB / "README.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
