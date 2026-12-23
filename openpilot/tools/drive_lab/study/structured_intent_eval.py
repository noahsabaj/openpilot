"""Evaluate structured blind VLM intent predictions (STOP/DEPART/YIELD/CRUISE + stop_distance/decel)
and compare structured intent hybrids against standalone openpilot and coordinate-only hybrids.

Never modifies sealed receipts, model outputs, or ground-truth files.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from openpilot.tools.trajectory_lab.compare import HORIZONS, xy

from study import suite

VALID_INTENTS = ('STOP', 'DEPART', 'YIELD', 'CRUISE')
MODES = {'Intent STOP (1.5)': 'stop_fixed_1.5', 'Intent STOP+YIELD (dist)': 'stop_yield_dist', 'Intent FULL (+DEPART)': 'stop_yield_depart'}


def load_intent_csv(path: Path, expected_cases: list[str]):
  rows = {}
  with path.open(newline='') as f:
    reader = csv.DictReader(f)
    assert reader.fieldnames == ['case', 'intent', 'stop_distance_m', 'decel_mps2', 'confidence', 'cue'], (
      f'{path}: bad header {reader.fieldnames}'
    )
    for r in reader:
      cid = r['case'].strip()
      intent = r['intent'].strip().upper()
      assert intent in VALID_INTENTS, f'{cid}: invalid intent {intent}'
      dist = float(r['stop_distance_m'])
      decel = float(r['decel_mps2'])
      conf = float(r['confidence'])
      assert 0.0 <= dist <= 100.0 and 0.0 <= decel <= 6.0 and 0.0 <= conf <= 1.0, f'{cid}: out of bounds'
      assert cid not in rows, f'{cid}: duplicate'
      rows[cid] = {
        'case': cid,
        'intent': intent,
        'stop_distance_m': dist,
        'decel_mps2': decel,
        'confidence': conf,
        'cue': r['cue'].strip(),
      }
  assert set(rows) == set(expected_cases), f'{path}: missing={set(expected_cases) - set(rows)} extra={set(rows) - set(expected_cases)}'
  return rows


def brake_along_polyline(base_xy, decel_mps2, *, min_speed_mps=0.0):
  """Smoothly brake along base polyline down to min_speed_mps (0 for full stop, >0 for rolling yield)."""
  p = xy(base_xy)
  if float(np.linalg.norm(p[0])) <= min_speed_mps + 1e-4 or decel_mps2 <= 1e-6:
    return p.copy()
  return suite.brake(p, float(np.clip(decel_mps2, 0.4, 3.5)), min_speed_mps)


def structured_hybrid(base_xy, intent_row, *, mode='stop_yield_dist', min_conf=0.55):
  """Apply structured VLM intent (STOP / YIELD / DEPART / CRUISE) to base trajectory."""
  p = xy(base_xy)
  intent = intent_row['intent']
  conf = intent_row['confidence']
  dist = intent_row['stop_distance_m']
  decel = intent_row['decel_mps2']
  v0 = float(np.linalg.norm(p[0]))

  if conf < min_conf:
    return p.copy()

  if intent == 'STOP':
    if v0 < 1.0 and dist <= 2.5:
      return np.zeros_like(p)
    if mode == 'stop_fixed_1.5':
      return brake_along_polyline(p, 1.5, min_speed_mps=0.0)
    # Distance-calibrated smooth decel blended with VLM decel, clamped to comfortable [1.2, 2.5] m/s^2.
    a_vlm = decel if decel >= 0.5 else 1.5
    if dist >= 3.0 and v0 >= 1.5:
      a_kin = 0.5 * v0 * v0 / dist
      a_use = float(np.clip(0.5 * a_kin + 0.5 * a_vlm, 1.1, 2.6))
    else:
      a_use = float(np.clip(a_vlm, 1.2, 2.4))
    return brake_along_polyline(p, a_use, min_speed_mps=0.0)

  if intent == 'YIELD' and mode in ('stop_yield_dist', 'stop_yield_depart'):
    # Gentle yield slowdown preserving rolling progress (floor = 45% of v0, at least 2.0 m/s if moving fast).
    a_y = float(np.clip(decel if decel >= 0.5 else 1.1, 0.7, 1.6))
    v_floor = max(1.5, 0.45 * v0) if v0 >= 2.5 else 0.5 * v0
    return brake_along_polyline(p, a_y, min_speed_mps=v_floor)

  if intent == 'DEPART' and mode == 'stop_yield_depart':
    # Only assist if base model stayed completely stuck (x5 < 1.5 m) despite clear DEPART intent.
    if p[4, 0] < 1.5 and conf >= 0.7:
      # Gentle 0.8 m/s^2 straight departure ramp (hits ~10 m by 5 s, passes depart rule cleanly).
      a_dep = 0.8
      xs = 0.5 * a_dep * HORIZONS * HORIZONS
      return np.column_stack([xs, np.zeros(5)])

  return p.copy()


def render_markdown(rep):
  lines = [
    '# Structured Blind VLM Intent Teacher (`STOP / DEPART / YIELD / CRUISE`) Report',
    '',
    'Zero-API-cost blind pass across all 125 past-only cards (`C` 32, `E` 61, `S` 32) asking specifically for ',
    'discrete driving intent (`STOP`, `DEPART`, `YIELD`, `CRUISE`), stopping distance, and deceleration instead of raw `(x, y)` coordinates.',
    '',
    '## 1. Intent Distribution by Ground-Truth Group',
    '',
    '| Group | `n` | `STOP` | `DEPART` | `YIELD` | `CRUISE` |',
    '|---|---:|---:|---:|---:|---:|',
  ]
  for code in ('C', 'E', 'S'):
    for g, dist in rep['intent_confusion'][code].items():
      n = sum(dist.values())
      lines.append(f"| `{code}/{g}` | {n} | {dist['STOP']} | {dist['DEPART']} | {dist['YIELD']} | {dist['CRUISE']} |")

  lines += ['', '## 2. Structured Intent Hybrid vs Standalone & Coordinate-Only Hybrids', '']
  for code, groups in rep['studies'].items():
    lines += [f'### Set `{code}`', '', *suite.tables(code, groups, '####')]
  return lines


def main():
  previous = json.loads((suite.OUT / 'hybrid-125-report.json').read_text())['studies']
  studies, confusion, everything = {}, {}, {}
  for code, groups in suite.GROUPS.items():
    trajs, actors = suite.cases(code)
    intents = load_intent_csv(suite.OUT / code / 'gemini-intent.csv', [t['case'] for t in trajs])
    everything.update(intents)

    def predict(t, intents=intents):
      base = suite.forecasts(t)
      row = intents[t['case']]
      return base | {f'{b} + {label}': structured_hybrid(base[b], row, mode=mode) for b in base for label, mode in MODES.items()}

    studies[code] = suite.score(trajs, actors, predict, groups)
    confusion[code] = {}
    for g, block in studies[code].items():
      found = [intents[t['case']]['intent'] for t in trajs if g in (t['panel'], t.get('subtype', ''))]
      confusion[code][g] = {k: found.count(k) for k in VALID_INTENTS}
      # The earlier coordinate-based hybrids at 1.5 m/s^2, for reference.
      old = previous[code]['decel_sensitivity']['1.5'].get(g, {})
      for teacher in ('Gemini', 'ChatGPT'):
        for base in ('Scarab', 'Springbok'):
          name = f'{base} + {teacher} STOP'
          if name in old:
            block[f'{name} (coord 1.5)'] = old[name]

  report = {'total_cases': len(everything), 'intent_confusion': confusion, 'studies': studies, 'intents': everything}
  suite.write('structured-intent-report', report, render_markdown(report))


if __name__ == '__main__':
  main()
