"""Closed-loop urban benchmark aggregation and Markdown/JSON report formatting."""

from __future__ import annotations

import numpy as np


def summarize_results(episodes: list[dict]) -> dict:
  """Aggregate episode-level telemetry per policy and per scenario family."""
  policies = sorted({e['policy'] for e in episodes})
  families = sorted({e['family'] for e in episodes})

  def _agg(rows: list[dict]) -> dict:
    n = len(rows)
    if n == 0:
      return {}
    return {
      'n': n,
      'full_pass': sum(1 for r in rows if r['full_pass']),
      'full_pass_pct': round(100.0 * sum(1 for r in rows if r['full_pass']) / n, 1),
      'mean_completion_pct': round(float(np.mean([r['route_completion_pct'] for r in rows])), 1),
      'collisions': sum(1 for r in rows if r['collision']),
      'red_light_runs': sum(1 for r in rows if r['red_light_run']),
      'stop_sign_misses': sum(1 for r in rows if r['stop_sign_miss']),
      'off_road': sum(1 for r in rows if r['off_road']),
      'timeouts': sum(1 for r in rows if r['timeout']),
      'mean_rms_lat_jerk': round(float(np.mean([r['rms_lat_jerk'] for r in rows])), 2),
      'mean_step_ms': round(float(np.mean([r['mean_step_ms'] for r in rows])), 2),
    }

  overall = {p: _agg([e for e in episodes if e['policy'] == p]) for p in policies}
  by_family = {
    f: {p: _agg([e for e in episodes if e['policy'] == p and e['family'] == f]) for p in policies}
    for f in families
  }
  return {'overall': overall, 'by_family': by_family, 'episodes': episodes}


def render_markdown(summary: dict) -> str:
  lines = [
    '# Closed-Loop Urban E2E Autopilot Benchmark (`eval25`, MetaDrive 0.5.0)',
    '',
    '20 Hz closed-loop simulation on Apple M5 Pro across 25 held-out seeded scenarios ',
    '(5 families × 5 seeds, zero overlap with Track-3 training seeds `>= 1000`).',
    '',
    '## Overall (`n=25` scenarios per policy)',
    '',
    '| Policy | Full Pass | Route Completion | Collisions | Red-Light Runs | Stop Misses | Off-Road | Timeouts | Step Latency |',
    '|---|---:|---:|---:|---:|---:|---:|---:|---:|',
  ]
  for pol, v in summary['overall'].items():
    lines.append(
      f"| `{pol}` | {v['full_pass']}/{v['n']} ({v['full_pass_pct']:.1f}%) | {v['mean_completion_pct']:.1f}% | " +
      f"{v['collisions']} | {v['red_light_runs']} | {v['stop_sign_misses']} | {v['off_road']} | {v['timeouts']} | {v['mean_step_ms']:.1f} ms |"
    )

  for fam, pol_map in summary['by_family'].items():
    lines += [
      '',
      f'### Family: `{fam}`',
      '',
      '| Policy | Full Pass | Completion | Collisions | Red Runs | Stop Miss | Off-Road |',
      '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for pol, v in pol_map.items():
      lines.append(
        f"| `{pol}` | {v['full_pass']}/{v['n']} ({v['full_pass_pct']:.1f}%) | {v['mean_completion_pct']:.1f}% | " +
        f"{v['collisions']} | {v['red_light_runs']} | {v['stop_sign_misses']} | {v['off_road']} |"
      )
  return '\n'.join(lines) + '\n'
