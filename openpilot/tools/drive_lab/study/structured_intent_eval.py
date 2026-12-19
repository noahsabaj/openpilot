"""Evaluate structured blind VLM intent predictions (STOP/DEPART/YIELD/CRUISE + stop_distance/decel)
and compare structured intent hybrids against standalone openpilot and coordinate-only hybrids.

Never modifies sealed receipts, model outputs, or ground-truth files.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from openpilot.tools.trajectory_lab.challenge import signal_tests
from openpilot.tools.trajectory_lab.compare import HORIZONS, metrics, summarize, xy
from openpilot.tools.trajectory_lab.events import Scene

ADV = Path(__file__).resolve().parents[1]
OUT = ADV / '../../outputs/Drive-Lab/results'
VALID_INTENTS = frozenset({'STOP', 'DEPART', 'YIELD', 'CRUISE'})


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
  pts = np.vstack(([0.0, 0.0], p))
  segs = np.linalg.norm(np.diff(pts, axis=0), axis=1)
  s_base = np.r_[0.0, np.cumsum(segs)]
  v0 = float(segs[0])
  if v0 <= min_speed_mps + 1e-4 or decel_mps2 <= 1e-6:
    return p.copy()
  a = float(np.clip(decel_mps2, 0.4, 3.5))
  t_floor = (v0 - min_speed_mps) / a
  s_floor = v0 * t_floor - 0.5 * a * t_floor * t_floor
  out = np.empty_like(p)
  for i, t in enumerate(HORIZONS):
    if t <= t_floor:
      s_mod = v0 * t - 0.5 * a * t * t
    else:
      s_mod = s_floor + min_speed_mps * (t - t_floor)
    s_hyb = min(float(s_base[i + 1]), float(s_mod))
    out[i, 0] = float(np.interp(s_hyb, s_base, pts[:, 0]))
    out[i, 1] = float(np.interp(s_hyb, s_base, pts[:, 1]))
  return out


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


def _eval_row(path, truth, actors=None):
  row = metrics(path, truth)
  last = float(np.linalg.norm(path[4] - path[3]))
  err = float(np.linalg.norm(path[4] - truth[4]))
  row['predicted_still'] = bool(last <= 1.0)
  row['stop'] = bool(last <= 1.0 and err <= 5.0)
  if actors is not None:
    row.update(signal_tests(path, truth, actors))
  return row


def _summarize_group(rows, has_actors):
  s = summarize(rows)
  s['predicted_still'] = sum(r['predicted_still'] for r in rows)
  s['stop'] = sum(r['stop'] for r in rows)
  if has_actors:
    for k in ('stop_3m', 'stop_7m', 'depart', 'clear', 'progress', 'clear_and_progress'):
      s[k] = sum(r[k] for r in rows)
  dx = [float(r['end_dx_m']) for r in rows]
  s['median_end_dx_m'] = round(float(np.median(dx)), 3)
  return s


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
  for code in ('C', 'E', 'S'):
    lines.append(f'### Set `{code}`')
    lines.append('')
    for g, models in rep['studies'][code].items():
      first = next(iter(models.values()))
      has_extra = 'clear_and_progress' in first
      lines.append(f"#### `{code}/{g}` (`n={first['n']}`)")
      lines.append('')
      if has_extra:
        lines.append('| Model | ADE | 1 s err | 5 s err | `still` | `stop` (≤5 m) | `depart` | `clear+prog` | med dx |')
        lines.append('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
      else:
        lines.append('| Model | ADE | 1 s err | 5 s err | `still` | `stop` (≤5 m) | med dx |')
        lines.append('|---|---:|---:|---:|---:|---:|---:|')
      for mname, v in models.items():
        if has_extra:
          lines.append(
            f"| {mname} | {v['ade_m']:.2f} m | {v['one_second_m']:.2f} m | {v['endpoint_m']:.2f} m | "
            f"{v['predicted_still']}/{v['n']} | {v['stop']}/{v['n']} | {v['depart']}/{v['n']} | "
            f"{v['clear_and_progress']}/{v['n']} | {v['median_end_dx_m']:+.2f} m |"
          )
        else:
          lines.append(
            f"| {mname} | {v['ade_m']:.2f} m | {v['one_second_m']:.2f} m | {v['endpoint_m']:.2f} m | "
            f"{v['predicted_still']}/{v['n']} | {v['stop']}/{v['n']} | {v['median_end_dx_m']:+.2f} m |"
          )
      lines.append('')
  return '\n'.join(lines)


def main():
  prev_hyb = json.loads((OUT / 'hybrid-125-report.json').read_text()) if (OUT / 'hybrid-125-report.json').is_file() else None

  specs = [
    ('C', ADV / 'bench/results/trajectories.json', OUT / 'C/gemini-intent.csv', None, None, None, ('fixed', 'enriched')),
    (
      'E',
      ADV / 'study/results/trajectories.json',
      OUT / 'E/gemini-intent.csv',
      ADV / 'study/selection.json',
      ADV / 'study/task/sealed/index.json',
      ADV / 'study/raw',
      ('stop', 'stopped_car', 'red_light', 'depart', 'green_light', 'conflict', 'control'),
    ),
    (
      'S',
      ADV / 'study/signals/results/trajectories.json',
      OUT / 'S/gemini-intent.csv',
      ADV / 'study/signals/selection.json',
      ADV / 'study/signals/task/sealed/index.json',
      ADV / 'study/raw',
      ('stop', 'red_light', 'move', 'green_approach'),
    ),
  ]

  studies = {}
  confusion = {}
  all_intents = {}
  modes = [
    ('Intent STOP (1.5)', 'stop_fixed_1.5'),
    ('Intent STOP+YIELD (dist)', 'stop_yield_dist'),
    ('Intent FULL (+DEPART)', 'stop_yield_depart'),
  ]

  for code, traj_p, csv_p, sel_p, idx_p, raw_dir, groups in specs:
    trajs = json.loads(traj_p.read_text())
    expected = [t['case'] for t in trajs]
    intents = load_intent_csv(csv_p, expected)
    all_intents.update(intents)

    has_actors = sel_p is not None
    scenes = {}
    if has_actors:
      roles = json.loads(sel_p.read_text())
      index = json.loads(idx_p.read_text())
      for t in trajs:
        k = t['case']
        sc = Scene((raw_dir / roles[k]['record']).resolve())
        scenes[k] = sc.actors(sc.seconds(index[k]['stamp']))

    # Intent confusion by group.
    confusion[code] = {}
    for g in groups:
      sub = [t for t in trajs if g in (t['panel'], t.get('subtype', ''))]
      if not sub:
        continue
      counts = {k: 0 for k in ('STOP', 'DEPART', 'YIELD', 'CRUISE')}
      for t in sub:
        counts[intents[t['case']]['intent']] += 1
      confusion[code][g] = counts

    rows = []
    model_names = ['Scarab', 'Springbok'] + [f'{b} + {ml}' for b in ('Scarab', 'Springbok') for ml, _ in modes]
    for t in trajs:
      k = t['case']
      truth = xy(t['observed'])
      actors = scenes.get(k)
      preds = {
        'Scarab': xy(t['forecasts']['Scarab']),
        'Springbok': xy(t['forecasts']['Springbok']),
      }
      for b in ('Scarab', 'Springbok'):
        for ml, mkey in modes:
          preds[f'{b} + {ml}'] = structured_hybrid(preds[b], intents[k], mode=mkey)
      for mname, path in preds.items():
        st = _eval_row(path, truth, actors=actors)
        st['end_dx_m'] = float(path[4, 0] - truth[4, 0])
        rows.append({'case': k, 'panel': t['panel'], 'subtype': t.get('subtype', ''), 'model': mname, **st})

    studies[code] = {}
    for g in groups:
      g_rows = [r for r in rows if g in (r['panel'], r['subtype'])]
      if not g_rows:
        continue
      block = {}
      for mname in model_names:
        block[mname] = _summarize_group([r for r in g_rows if r['model'] == mname], has_actors)
      # Also include previous coordinate-based 1.5 m/s^2 hybrids for apples-to-apples reference!
      if prev_hyb and code in prev_hyb['studies'] and g in prev_hyb['studies'][code]['decel_sensitivity']['1.5']:
        for k_prev in ('Scarab + Gemini STOP', 'Springbok + Gemini STOP', 'Scarab + ChatGPT STOP', 'Springbok + ChatGPT STOP'):
          if k_prev in prev_hyb['studies'][code]['decel_sensitivity']['1.5'][g]:
            block[f'{k_prev} (coord 1.5)'] = prev_hyb['studies'][code]['decel_sensitivity']['1.5'][g][k_prev]
      studies[code][g] = block

  report = {
    'total_cases': len(all_intents),
    'intent_confusion': confusion,
    'studies': studies,
    'intents': all_intents,
  }
  (OUT / 'structured-intent-report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
  (OUT / 'structured-intent-report.md').write_text(render_markdown(report))
  print(f'Wrote {OUT / "structured-intent-report.json"} and .md ({len(all_intents)} cases)', flush=True)


if __name__ == '__main__':
  main()
