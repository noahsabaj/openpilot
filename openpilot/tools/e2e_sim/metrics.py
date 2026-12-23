"""Closed-loop urban benchmark aggregation and Markdown/JSON report formatting."""

from __future__ import annotations

import numpy as np

# policies.py feeds these the simulator's own camera views, not the views the openpilot model expects.
WRONG_CAMERA_GEOMETRY = ('stock_scarab', 'hybrid_v1')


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


def caveats(summary: dict) -> list[str]:
  """Known faults of `eval25` that change how its rows can be read."""
  lines = []
  invalid = [p for p in summary['overall'] if p in WRONG_CAMERA_GEOMETRY]
  if invalid:
    lines += [
      '',
      f"{' and '.join(f'`{p}`' for p in invalid)}: invalid as openpilot baselines. The model received images with the wrong camera geometry: "
      + 'wrong field of view, wrong horizon and a camera about 1.8 m above the road. Do not use these rows to compare anything with openpilot.',
    ]
  turns = [e for e in summary['episodes'] if e['family'] == 'urban_route_turns']
  if any(e['scenario_id'] == 'T04' for e in turns):
    real = [e for e in turns if e['scenario_id'] != 'T04']
    lines += [
      '',
      'T04 is not a turn. Its map has no left branch, so the route goes straight. Passes on the real turns: '
      + ', '.join(f"`{p}` {sum(e['full_pass'] for e in rows)}/{len(rows)}" for p in summary['overall'] if (rows := [e for e in real if e['policy'] == p]))
      + '.',
    ]
  return lines


def render_markdown(summary: dict) -> str:
  def label(pol):
    return f'`{pol}`' + (' (invalid)' if pol in WRONG_CAMERA_GEOMETRY else '')

  scenarios = max(v['n'] for v in summary['overall'].values())
  lines = [
    '# Closed-Loop Urban E2E Autopilot Benchmark (`eval25`, MetaDrive 0.5.0)',
    '',
    f"20 Hz closed-loop simulation of {scenarios} development scenarios in {len(summary['by_family'])} families.",
    'Their seeds do not overlap the training seeds (`>= 1000`), but the suite was reused during development. It is not a held-out test.',
    '',
    f'## Overall (`n={scenarios}` scenarios per policy)',
    '',
    '| Policy | Full Pass | Route Completion | Collisions | Red-Light Runs | Stop Misses | Off-Road | Timeouts | Step Latency |',
    '|---|---:|---:|---:|---:|---:|---:|---:|---:|',
  ]
  for pol, v in summary['overall'].items():
    lines.append(
      f"| {label(pol)} | {v['full_pass']}/{v['n']} ({v['full_pass_pct']:.1f}%) | {v['mean_completion_pct']:.1f}% | " +
      f"{v['collisions']} | {v['red_light_runs']} | {v['stop_sign_misses']} | {v['off_road']} | {v['timeouts']} | {v['mean_step_ms']:.1f} ms |"
    )

  lines += caveats(summary)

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
        f"| {label(pol)} | {v['full_pass']}/{v['n']} ({v['full_pass_pct']:.1f}%) | {v['mean_completion_pct']:.1f}% | " +
        f"{v['collisions']} | {v['red_light_runs']} | {v['stop_sign_misses']} | {v['off_road']} |"
      )
  return '\n'.join(lines) + '\n'
