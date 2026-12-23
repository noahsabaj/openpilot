"""Produce the local study guide from completed evidence. Never substitute preview results."""

from pathlib import Path

from e2e_planner.causal import checksum

from .aggregate import LABELS_1_0_0, TITLES, read, require
from .selection_report import outcome

LAB = Path("../../outputs/Drive-Lab")
R = LAB / "results"
RUN = Path("experiments/run")


def check_narrative(results, old):
    """Stop when a fixed sentence of the guide no longer describes the results."""
    sim, rows, pairs = results["overall"], results["rows"], results["pairs"]
    cameras = ("front", "forward", "seven")
    case = {arm: {row["scenario_id"]: row for row in rows[arm]} for arm in rows}
    require(sim["seven"]["red_light_run"] == sim["seven"]["off_road"] == 0, "red crossings or route departures were recorded")
    require(pairs["seven_minus_forward"]["delta_pp"] <= 0, "extra views improved the pass rate")

    # The stop that separated seven cameras from three.
    require(
        pairs["seven_minus_forward"]["lost"] == ["test-2-006"] and not pairs["seven_minus_forward"]["gained"],
        "different cases separate seven cameras from three",
    )
    require(not any(sum(case[arm]["test-2-006"]["detections"].values()) for arm in cameras), "the stop had detections")
    stop = case["seven"]["test-2-006"]
    require(stop["stop_sign_miss"] and stop["checks"]["max_hold_ticks"] == 8, "the stop was not two ticks short of ten")

    # The pedestrian collision.
    hits = {arm: [row for row in rows[arm] if row["collision"]] for arm in ("sim", *cameras)}
    require(
        not hits["sim"] and all([row["scenario_id"] for row in hits[arm]] == ["test-5-014"] for arm in cameras),
        "the cameras did not share one collision",
    )
    hit = case["seven"]["test-5-014"]
    require(hit["family"] == "pedestrian_crossing" and hit["steps"] == 132, "the collision was not at 6.6 seconds")
    trace = RUN / "holdout/traces/test-5-014_seven.json"
    require(checksum(trace) == hit["trace_sha256"], "changed action trace")
    trace = read(trace)
    samples = [dict(zip(trace["columns"], row, strict=True)) for row in trace["samples"]]
    require(next((s["tick"] for s in samples if s["tracks"]), None) == 84, "the first confirmed track was not at 4.2 seconds")
    require(
        hit["first_brake_tick"] is None and min(s["model_accel"] for s in samples) >= -1, "the planner braked for the pedestrian"
    )

    # Turns. The design draws exposure either below 0.85 or above 0.92.
    exposure = {s["scenario_id"]: s["exposure"] for s in read(R / "sim/holdout/design.json")["scenes"]}
    late = [row for row in rows["seven"] if row["timeout"]]
    require(
        len(late) == 5 and all(row["family"] == "urban_route_turns" and exposure[row["scenario_id"]] <= 0.85 for row in late),
        "the timeouts were not five dim turns",
    )

    # The original scenarios.
    require(
        old["overall"]["sim"]["full_pass"] == old["overall"]["seven"]["full_pass"], "the inputs differ on the original replay"
    )
    highway = [row for arm in ("sim", "seven") for row in old["rows"][arm] if row["scenario_id"] in ("H00", "H01")]
    require(len(highway) == 4 and all(row["full_pass"] for row in highway), "a highway case failed")
    prior = read(RUN / "screen/road_r2/legacy/episodes/H01_seven.json")
    require(results["checkpoint"] == prior["policy"] + ".pt", "H01 was replayed earlier with another checkpoint")
    require(prior["timeout"] and round(prior["route_completion_pct"], 1) == 98.7, "H01 had no earlier timeout")


def main():
    results = read(R / "sim/holdout/results.json")
    old = read(R / "sim/legacy/results.json")
    require(results["split"] == "test" and results["cases"] == 140 and results["episodes"] == 560, "incomplete benchmark")
    check_narrative(results, old)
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
    tests = R / "provenance/checks.json"
    captures = read(R / "provenance/snapshot.json")
    recorded, record = "", ""
    # A dated record kept by hand. No command writes it.
    if tests.exists():
        counts = read(tests)
        require(counts["failures"] == 0, "the recorded software checks had failures")
        recorded = f"The software checks recorded {counts['passed']} passes and {counts['skipped']} skips with no failures. The skipped checks were in host safety tests. "
        record = " · [Test record](results/provenance/checks.json)"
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
        f"Using seven-camera tracking, the selected policy passed **{seven['full_pass']} of 140** previously unseen simulated scenarios. "
        f"With simulator-supplied tracks it passed **{ref['full_pass']} of 140**. The difference was **{delta['delta_pp']:+.1f} percentage points** "
        f"with a paired 95% interval from {lo:+.1f} to {hi:+.1f} points. "
        f"The seven-camera runs recorded **{seven['collision']} collision{'s' if seven['collision'] != 1 else ''}**, {seven['stop_sign_miss']} missed stop{'s' if seven['stop_sign_miss'] != 1 else ''} and {seven['timeout']} timeouts. No red-light crossings or route departures were recorded.",
        "",
        "All four inputs used the same neural checkpoint, route information, required stops and host odometry. "
        "The camera policies cannot read actor positions from the simulator. The forward image updates on every tick. The detector processes the camera group every fourth tick. "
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
        f"Seven cameras passed {delta['more_passes']} cases the reference missed and missed {delta['fewer_passes']} cases the reference passed. "
        f"The corresponding difference versus three forward views was {pairs['seven_minus_forward']['delta_pp']:+.1f} points. "
        "The comparison changes the tracker and measurement errors as well as the object source. It does not establish vehicle safety.",
        "",
        f"The lowest seven-camera completion count was {group['full_pass']}/{group['n']} on {LABELS_1_0_0[worst].lower()}. "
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
        f"Both input types passed {old['overall']['seven']['full_pass']}/25 on the full original development replay. The numbers in parentheses are simulation ticks to the goal.",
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
        recorded
        + "The private model kit is outside the local website. Raw owner recordings are excluded from both the kit and the repository.",
        "",
        "[Registered protocol](https://github.com/noahsabaj/openpilot/blob/2e156f4f6c2bb05b3bcec9f09cd8e64d68aadd7d/openpilot/tools/drive_lab/PROTOCOL.md)"
        + record,
        "",
        "[Research source and commands](https://github.com/noahsabaj/openpilot/tree/research/offline-trajectory-lab/openpilot/tools/drive_lab) · [Integrity checks](results/provenance/release.json) · [Third-party credits](results/sources.txt)",
        "",
        "Argoverse 2 imagery and derived measurements are from Argo AI, LLC under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). This is a noncommercial offline research project.",
    ]
    extra = [
        "## What failed and what to investigate next",
        "",
        "The extra views improved the ability to locate nearby objects on recorded streets. They did not improve the simulation pass rate. "
        "On the sole stop that separated seven cameras from three, none of the image configurations registered any detections. The seven-camera run was two ticks short of the stop duration. That outcome alone cannot show that rear views made the planner worse.",
        "",
        "All three camera configurations resulted in a collision at the same simulated pedestrian crossing. The seven-camera trace had a confirmed track by 4.2 seconds. The planner did not request deceleration greater than 1 m/s² before the simulator registered contact at 6.6 seconds. "
        "The next development priority is a pedestrian who stops briefly and then crosses. Measure the delay from renewed movement to braking and retain nearby noncrossing people as controls.",
        "",
        "Both highway cases passed the latest replay. The same checkpoint previously timed out on H01 at 98.7% progress. All five timeouts in the new test were turns at low image exposure.",
    ]
    if (R / "sim/diagnostics/results.json").exists():
        diag = read(R / "sim/diagnostics/results.json")
        h = next(row for row in diag["cases"] if row["case"] == "H01")
        extra.extend(
            [
                "",
                f"H01 passed {sum(r['passed'] for r in h['repeats'])} of 3 additional fixed-checkpoint repeats. [Failure analysis](results/sim/diagnostics/report.md) · [Instrumented crossing video](results/sim/diagnostics/pedestrian-replay.mp4)",
            ]
        )
    if (R / "sim/conditions/results.json").exists():
        follow = read(R / "sim/conditions/results.json")
        t = follow["stats"]["urban_route_turns"]["effects"]
        extra.extend(
            [
                "",
                "The first design coupled turn direction with rain. In a separate exploratory check, 24 additional scenes each ran under six image conditions. "
                f"Across the 12 turns, dimming the image from 1.0 to 0.52 changed the average pass rate by {t['dim_minus_normal']['delta_pp']:+.1f} percentage points. "
                f"Adding synthetic rain versus clear imagery changed it by {t['rain_minus_clear']['delta_pp']:+.1f} points. "
                "These 144 additional runs stay separate from the 560 registered trials. [Matched conditions](results/sim/conditions/report.md)",
            ]
        )
    extra.extend(
        [
            "",
            "The exploratory Scarab correction did not reproduce its development gain in the additional road sample. It is excluded from the simulator.",
            "",
        ]
    )
    start = lines.index("## Reproduction")
    lines[start:start] = extra
    (LAB / "README.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
