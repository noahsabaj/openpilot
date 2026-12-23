"""Offline zero-training 4-way and hybrid intent-plus-kinematics benchmark across C, E, and S.

Never modifies sealed receipts, model outputs, or ground-truth files.
"""

import json
from pathlib import Path
import tempfile

import numpy as np

from openpilot.tools.trajectory_lab import entrants
from openpilot.tools.trajectory_lab.compare import read_entry, validate_manifest, xy

from study import suite

DECELS = (1.5, 2.0, 2.5)
PRIMARY_DECEL = 2.0
BASE_MODELS = ('Scarab', 'Springbok')
TEACHERS = ('Gemini (blind)', 'ChatGPT session')
GROUPS = {
  'C': suite.GROUPS['C'],
  'E': ('stop', 'depart', 'conflict', 'control', 'red_light', 'stopped_car', 'green_light'),
  'S': ('stop', 'move', 'red_light', 'green_approach'),
}


def hybrid_path(base_xy, teacher_xy, decel_mps2):
  """Gate a base trajectory with a teacher's discrete STOP signal using smooth deceleration."""
  p = xy(base_xy)
  q = xy(teacher_xy)
  if float(np.linalg.norm(q[4] - q[3])) > 1.0:
    return p.copy()
  return suite.brake(p, float(decel_mps2))


def load_gemini_csv(study_code, task_dir, csv_path, jsonl_path):
  if not jsonl_path.exists():
    entrants.convert(csv_path, task_dir, jsonl_path)
  else:
    with tempfile.TemporaryDirectory() as tmp:
      check_path = Path(tmp) / 'check.jsonl'
      entrants.convert(csv_path, task_dir, check_path)
      assert check_path.read_text() == jsonl_path.read_text(), f'{study_code}: {jsonl_path} disagrees with {csv_path}'
  manifest = validate_manifest(json.loads((task_dir / 'card-manifest.json').read_text()))
  preds = read_entry(jsonl_path, manifest)
  assert len(preds) == len(manifest), f'{study_code}: incomplete gemini predictions'
  return preds


def summary(rows):
  return suite.summarize_group(rows) | {'mean_end_dx_m': round(float(np.mean([r['end_dx_m'] for r in rows])), 3)}


def evaluate_study(code):
  trajs, actors = suite.cases(code)
  folder = suite.FOLDERS[code]
  blind = load_gemini_csv(code, folder / 'task', suite.OUT / code / 'gemini-blind.csv', folder / 'gemini-blind.jsonl')

  def predict(t, decel, standalone):
    base = suite.forecasts(t)
    teachers = {'ChatGPT session': xy(t['forecasts']['ChatGPT session']), 'Gemini (blind)': xy(blind[t['case']])}
    mixed = {f'{b} + {name.split()[0]} STOP': hybrid_path(base[b], teachers[name], decel) for b in BASE_MODELS for name in TEACHERS}
    return base | teachers | mixed if standalone else mixed

  main = suite.score(trajs, actors, lambda t: predict(t, PRIMARY_DECEL, True), GROUPS[code], summary)
  sensitivity = {f'{d:.1f}': suite.score(trajs, actors, lambda t, d=d: predict(t, d, False), GROUPS[code], summary) for d in DECELS}
  # Standalone Gemini scores in the format of the S study.
  alone = {g: models['Gemini (blind)'] for g, models in main.items()}
  suite.save(suite.OUT / code / 'gemini-blind-scores.json', json.dumps(alone, indent=2, allow_nan=False) + '\n')
  return {'cases': len(trajs), 'groups': main, 'decel_sensitivity': sensitivity}


def render_markdown(report):
  lines = [
    '# 125-Case 4-Way & Hybrid Intent + Kinematics Evaluation',
    '',
    'Zero-training offline hybrid: keep base model (`Scarab` / `Springbok`) polyline geometry and initial speed; ',
    'when the teacher (`Gemini (blind)` or `ChatGPT session`) predicts `STOP` (`|q[4]-q[3]| <= 1.0 m`), clamp ',
    f'cumulative arc length to a smooth braking curve at `a_brake = {PRIMARY_DECEL:.1f} m/s^2` (sensitivity: `1.5`, `2.5 m/s^2`).',
    '',
  ]
  for code, st in report['studies'].items():
    lines += [f"## Set `{code}` ({st['cases']} cases)", '', *suite.tables(code, st['groups'])]

  lines.append('## Deceleration sensitivity (`a_brake` = 1.5 / 2.0 / 2.5 m/s²)')
  lines.append('')
  for code, focus_groups in [('C', ('fixed',)), ('E', ('stop', 'stopped_car', 'conflict', 'control')), ('S', ('stop', 'red_light', 'move'))]:
    sens = report['studies'][code]['decel_sensitivity']
    for g in focus_groups:
      if g not in sens['2.0']:
        continue
      lines.append(f'- **`{code}/{g}`**:')
      for name in sens['2.0'][g]:
        parts = []
        for d in ('1.5', '2.0', '2.5'):
          v = sens[d][g][name]
          extra = f", cp={v['clear_and_progress']}/{v['n']}" if 'clear_and_progress' in v else ''
          parts.append(f"{d}: ADE {v['ade_m']:.2f}m, stop {v['stop']}/{v['n']}{extra}")
        lines.append(f"  - {name} — " + ' | '.join(parts))
  lines.append('')
  return lines


def main():
  studies = {code: evaluate_study(code) for code in suite.GROUPS}
  report = {
    'primary_decel_mps2': PRIMARY_DECEL,
    'decels_mps2': list(DECELS),
    'total_cases': sum(s['cases'] for s in studies.values()),
    'studies': studies,
  }
  suite.write('hybrid-125-report', report, render_markdown(report))


if __name__ == '__main__':
  main()
