"""Aggregate passive shadow-mode events and mine top-15 priority edge cases for DAgger/review."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

ADV = Path(__file__).absolute().parents[1]
DEFAULT_IN = ADV / "../../outputs/Drive-Lab/results/shadow/shadow-events.jsonl"
DEFAULT_OUT = ADV / "../../outputs/Drive-Lab/results/shadow"


def render_md(rep: dict) -> str:
    lines = [
        "# Passive Shadow-Mode Failure Mining Report (Sets `E` & `S`)",
        "",
        "An offline comparison of `E2EUrbanPlanner` with and without Scarab features,",
        "Stock Scarab (`driving_supercombo.onnx`), and 360° BEV sidecar alerts across **93 real-world urban clips**.",
        "",
        f"- **Total events:** `{rep['total_events']}` (`E`: `{rep['by_study']['E']['n']}`, `S`: `{rep['by_study']['S']['n']}`)",
        f"- **Brake/Stop disagreements:** `{rep['brake_disagree_n']}/{rep['total_events']}` (`{rep['brake_disagree_pct']:.1f}%`)",
        f"- **Stop probability changed by at least 0.35 when Scarab features were omitted:** `{rep['ablation_changed_n']}/{rep['total_events']}` (`{rep['ablation_changed_pct']:.1f}%`)",
        f"- **Camera alerts** appeared in {rep['bev_alert_clips']} of the {rep['bev_available']} available seven-camera clips. Missing coverage is recorded separately. These are advisory flags.",
        f"- **Retrospective Scarab stop discrepancies flagged for review** `{rep['scarab_miss_flagged']}/{rep['scarab_miss_total']}`",
        "",
        "## Per-Panel Divergence Summary",
        "",
        "| Study / Panel | N | Brake Disagree | Feature ablation | Mean Steer Div (m) | BEV Alert Clips | Mean Score |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key, s in rep["by_panel"].items():
        lines.append(
            f"| `{key}` | {s['n']} | {s['brake_disagree']} | {s['ablation_changed']} | {s['mean_steer_div_m']:.2f} | {s['bev_alert_clips']} | {s['mean_score']:.2f} |"
        )
    lines.extend(
        [
            "",
            "## Top-15 Priority Edge Cases Mined for DAgger / Review",
            "",
            "The score uses only how far the models diverge. Camera alerts are listed for information, because only some clips have camera coverage.",
            "",
            "| Rank | Case | Panel | Score | E2E `p_stop` | RGB `p_stop` | Scarab Last (m) | Steer Div (m) | BEV Alerts | Post-Hoc Obs Stopped |",
            "|---:|---|---|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for rank, ev in enumerate(rep["top_15"], 1):
        lines.append(
            f"| {rank} | `{ev['case']}` | `{ev['study']}/{ev['panel']}` | **{ev['divergence_score']:.2f}** | "
            f"{ev['e2e_p_stop']:.2f} | {ev['e2e_p_stop_rgb_only']:.2f} | {ev['scarab_last_step_m']:.2f} | "
            f"{ev['steer_div_5s_m']:.2f} | {ev['bev_alert_count'] if ev['bev_alert_count'] is not None else 'n/a'} | {'yes' if ev['posthoc_obs_stopped'] else 'no'} |"
        )
    lines.append("")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--events", type=Path, default=DEFAULT_IN)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = p.parse_args()

    events = [json.loads(line) for line in args.events.read_text().splitlines() if line.strip()]
    n = len(events)
    by_study: dict[str, list[dict]] = defaultdict(list)
    by_panel: dict[str, list[dict]] = defaultdict(list)
    for ev in events:
        by_study[ev["study"]].append(ev)
        by_panel[f"{ev['study']}/{ev['panel']}"].append(ev)

    study_sum = {}
    for st, rows in sorted(by_study.items()):
        study_sum[st] = {
            "n": len(rows),
            "brake_disagree": sum(r["brake_disagree"] for r in rows),
            "ablation_changed": sum(r["scarab_ablation_changed"] for r in rows),
            "bev_alert_clips": sum((r["bev_alert_count"] or 0) > 0 for r in rows),
            "mean_score": round(sum(r["divergence_score"] for r in rows) / max(1, len(rows)), 2),
        }

    panel_sum = {}
    for pk, rows in sorted(by_panel.items()):
        panel_sum[pk] = {
            "n": len(rows),
            "brake_disagree": sum(r["brake_disagree"] for r in rows),
            "ablation_changed": sum(r["scarab_ablation_changed"] for r in rows),
            "mean_steer_div_m": round(sum(r["steer_div_5s_m"] for r in rows) / max(1, len(rows)), 2),
            "bev_alert_clips": sum((r["bev_alert_count"] or 0) > 0 for r in rows),
            "mean_score": round(sum(r["divergence_score"] for r in rows) / max(1, len(rows)), 2),
        }

    top_15 = sorted(events, key=lambda r: (-r["divergence_score"], r["case"]))[:15]
    sc_miss = [r for r in events if r["posthoc_gt_stop_miss_scarab"]]
    sc_flagged = sum(r["brake_disagree"] or r["divergence_score"] >= 2.0 for r in sc_miss)
    bd_n = sum(r["brake_disagree"] for r in events)
    changed_n = sum(r["scarab_ablation_changed"] for r in events)

    rep = {
        "total_events": n,
        "bev_available": sum(bool(r.get("bev_available")) for r in events),
        "brake_disagree_n": bd_n,
        "brake_disagree_pct": round(100.0 * bd_n / max(1, n), 1),
        "ablation_changed_n": changed_n,
        "ablation_changed_pct": round(100.0 * changed_n / max(1, n), 1),
        "bev_alert_clips": sum((r["bev_alert_count"] or 0) > 0 for r in events),
        "scarab_miss_total": len(sc_miss),
        "scarab_miss_flagged": sc_flagged,
        "by_study": study_sum,
        "by_panel": panel_sum,
        "top_15": top_15,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "shadow-report.json").write_text(json.dumps(rep, indent=2) + "\n")
    (args.out / "shadow-report.md").write_text(render_md(rep))
    print(
        f"Wrote {args.out / 'shadow-report.json'} and .md (top={top_15[0]['case']} score={top_15[0]['divergence_score']})",
        flush=True,
    )


if __name__ == "__main__":
    main()
