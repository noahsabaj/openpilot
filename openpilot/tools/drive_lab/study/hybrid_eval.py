"""Offline zero-training 4-way and hybrid intent-plus-kinematics benchmark across C, E, and S.

Never modifies sealed receipts, model outputs, or ground-truth files.
"""

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from openpilot.tools.trajectory_lab import entrants
from openpilot.tools.trajectory_lab.challenge import signal_tests
from openpilot.tools.trajectory_lab.compare import HORIZONS, metrics, read_entry, summarize, validate_manifest, xy
from openpilot.tools.trajectory_lab.events import Scene

ADV = Path(__file__).resolve().parents[1]
OUT = ADV / '../../outputs/Drive-Lab/results'
DECELS = (1.5, 2.0, 2.5)
PRIMARY_DECEL = 2.0
BASE_MODELS = ('Scarab', 'Springbok')
TEACHERS = ('Gemini (blind)', 'ChatGPT session')


def hybrid_path(base_xy, teacher_xy, decel_mps2):
  """Gate a base trajectory with a teacher's discrete STOP signal using smooth deceleration."""
  p = xy(base_xy)
  q = xy(teacher_xy)
  if float(np.linalg.norm(q[4] - q[3])) > 1.0:
    return p.copy()
  pts = np.vstack(([0.0, 0.0], p))
  segs = np.linalg.norm(np.diff(pts, axis=0), axis=1)
  s_base = np.r_[0.0, np.cumsum(segs)]
  v0 = float(segs[0])
  t_stop = v0 / float(decel_mps2)
  s_max = 0.5 * v0 * v0 / float(decel_mps2)
  out = np.empty_like(p)
  for i, t in enumerate(HORIZONS):
    s_brake = v0 * t - 0.5 * decel_mps2 * t * t if t <= t_stop else s_max
    s_hyb = min(float(s_base[i + 1]), float(s_brake))
    out[i, 0] = float(np.interp(s_hyb, s_base, pts[:, 0]))
    out[i, 1] = float(np.interp(s_hyb, s_base, pts[:, 1]))
  return out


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
  s['mean_end_dx_m'] = round(float(np.mean(dx)), 3)
  return s


def evaluate_study(study_code, trajs_path, task_dir, csv_path, jsonl_path, *, selection_path=None, index_path=None, raw_dir=None, save_standalone=True):
  trajs = json.loads(trajs_path.read_text())
  gem_preds = load_gemini_csv(study_code, task_dir, csv_path, jsonl_path)
  has_actors = selection_path is not None
  roles = json.loads(selection_path.read_text()) if has_actors else None
  index = json.loads(index_path.read_text()) if has_actors else None

  scenes = {}
  if has_actors:
    for t in trajs:
      k = t['case']
      folder = (raw_dir / roles[k]['record']).resolve()
      scene = Scene(folder)
      sec = scene.seconds(index[k]['stamp'])
      scenes[k] = scene.actors(sec)

  # Build model prediction dict per case for standalone + hybrid (at all decels).
  def model_names(decel=PRIMARY_DECEL):
    hybs = [f'{b} + {t.split()[0]} STOP' for b in BASE_MODELS for t in TEACHERS]
    if decel == PRIMARY_DECEL:
      return [*BASE_MODELS, 'ChatGPT session', 'Gemini (blind)', *hybs]
    return hybs

  rows_by_decel = {d: [] for d in DECELS}
  for t in trajs:
    k = t['case']
    truth = xy(t['observed'])
    actors = scenes.get(k)
    preds = {
      'Scarab': xy(t['forecasts']['Scarab']),
      'Springbok': xy(t['forecasts']['Springbok']),
      'ChatGPT session': xy(t['forecasts']['ChatGPT session']),
      'Gemini (blind)': xy(gem_preds[k]),
    }
    for d in DECELS:
      entries = dict(preds) if d == PRIMARY_DECEL else {}
      for b in BASE_MODELS:
        for teacher in TEACHERS:
          label = f'{b} + {teacher.split()[0]} STOP'
          entries[label] = hybrid_path(preds[b], preds[teacher], d)
      for name, p in entries.items():
        stats = _eval_row(p, truth, actors=actors)
        stats['end_dx_m'] = float(p[4, 0] - truth[4, 0])
        rows_by_decel[d].append(
          {
            'case': k,
            'panel': t['panel'],
            'subtype': t.get('subtype', ''),
            'model': name,
            **stats,
          }
        )

  if study_code == 'C':
    groups = ('fixed', 'enriched')
  elif study_code == 'E':
    groups = ('stop', 'depart', 'conflict', 'control', 'red_light', 'stopped_car', 'green_light')
  else:
    groups = ('stop', 'move', 'red_light', 'green_approach')

  # Export standalone Gemini (blind) scores matching existing S format.
  if save_standalone:
    gem_out = {}
    for g in groups:
      sub = [r for r in rows_by_decel[PRIMARY_DECEL] if r['model'] == 'Gemini (blind)' and g in (r['panel'], r['subtype'])]
      if sub:
        gem_out[g] = _summarize_group(sub, has_actors)
    (OUT / study_code / 'gemini-blind-scores.json').write_text(json.dumps(gem_out, indent=2, allow_nan=False) + '\n')

  result = {'cases': len(trajs), 'groups': {}, 'decel_sensitivity': {}}
  for g in groups:
    g_rows = [r for r in rows_by_decel[PRIMARY_DECEL] if g in (r['panel'], r['subtype'])]
    if not g_rows:
      continue
    result['groups'][g] = {}
    for name in model_names(PRIMARY_DECEL):
      sub = [r for r in g_rows if r['model'] == name]
      result['groups'][g][name] = _summarize_group(sub, has_actors)

  for d in DECELS:
    key = f'{d:.1f}'
    result['decel_sensitivity'][key] = {}
    for g in groups:
      g_rows = [r for r in rows_by_decel[d] if g in (r['panel'], r['subtype'])]
      if not g_rows:
        continue
      result['decel_sensitivity'][key][g] = {}
      for b in BASE_MODELS:
        for teacher in TEACHERS:
          name = f'{b} + {teacher.split()[0]} STOP'
          sub = [r for r in g_rows if r['model'] == name]
          result['decel_sensitivity'][key][g][name] = _summarize_group(sub, has_actors)
  return result


def render_markdown(report):
  lines = [
    '# 125-Case 4-Way & Hybrid Intent + Kinematics Evaluation',
    '',
    'Zero-training offline hybrid: keep base model (`Scarab` / `Springbok`) polyline geometry and initial speed; ',
    'when the teacher (`Gemini (blind)` or `ChatGPT session`) predicts `STOP` (`|q[4]-q[3]| <= 1.0 m`), clamp ',
    f'cumulative arc length to a smooth braking curve at `a_brake = {PRIMARY_DECEL:.1f} m/s^2` (sensitivity: `1.5`, `2.5 m/s^2`).',
    '',
  ]
  for code in ('C', 'E', 'S'):
    if code not in report['studies']:
      continue
    st = report['studies'][code]
    lines.append(f"## Set `{code}` ({st['cases']} cases)")
    lines.append('')
    for g, models in st['groups'].items():
      first = next(iter(models.values()))
      has_extra = 'clear_and_progress' in first
      lines.append(f"### `{code}/{g}` (`n={first['n']}`)")
      lines.append('')
      if has_extra:
        lines.append('| Model | ADE | 1 s err | 5 s err | `still` | `stop` (≤5 m) | `depart` | `clear+prog` | med dx |')
        lines.append('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
      else:
        lines.append('| Model | ADE | 1 s err | 5 s err | `still` | `stop` (≤5 m) | med dx |')
        lines.append('|---|---:|---:|---:|---:|---:|---:|')
      for name, v in models.items():
        if has_extra:
          lines.append(
            f"| {name} | {v['ade_m']:.2f} m | {v['one_second_m']:.2f} m | {v['endpoint_m']:.2f} m | "
            f"{v['predicted_still']}/{v['n']} | {v['stop']}/{v['n']} | {v['depart']}/{v['n']} | "
            f"{v['clear_and_progress']}/{v['n']} | {v['median_end_dx_m']:+.2f} m |"
          )
        else:
          lines.append(
            f"| {name} | {v['ade_m']:.2f} m | {v['one_second_m']:.2f} m | {v['endpoint_m']:.2f} m | "
            f"{v['predicted_still']}/{v['n']} | {v['stop']}/{v['n']} | {v['median_end_dx_m']:+.2f} m |"
          )
      lines.append('')

  lines.append('## Deceleration sensitivity (`a_brake` = 1.5 / 2.0 / 2.5 m/s²)')
  lines.append('')
  for code, focus_groups in [('C', ('fixed',)), ('E', ('stop', 'stopped_car', 'conflict', 'control')), ('S', ('stop', 'red_light', 'move'))]:
    if code not in report['studies']:
      continue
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
  return '\n'.join(lines)


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument('--only-available', action='store_true', help='Score whichever of C, E, S have gemini-blind.csv present.')
  args = p.parse_args()

  specs = [
    (
      'C',
      dict(
        trajs_path=ADV / 'bench/results/trajectories.json',
        task_dir=ADV / 'bench/task',
        csv_path=OUT / 'C/gemini-blind.csv',
        jsonl_path=ADV / 'bench/gemini-blind.jsonl',
      ),
    ),
    (
      'E',
      dict(
        trajs_path=ADV / 'study/results/trajectories.json',
        task_dir=ADV / 'study/task',
        csv_path=OUT / 'E/gemini-blind.csv',
        jsonl_path=ADV / 'study/gemini-blind.jsonl',
        selection_path=ADV / 'study/selection.json',
        index_path=ADV / 'study/task/sealed/index.json',
        raw_dir=ADV / 'study/raw',
      ),
    ),
    (
      'S',
      dict(
        trajs_path=ADV / 'study/signals/results/trajectories.json',
        task_dir=ADV / 'study/signals/task',
        csv_path=OUT / 'S/gemini-blind.csv',
        jsonl_path=ADV / 'study/signals/gemini-blind.jsonl',
        selection_path=ADV / 'study/signals/selection.json',
        index_path=ADV / 'study/signals/task/sealed/index.json',
        raw_dir=ADV / 'study/raw',
      ),
    ),
  ]

  studies = {}
  for code, kwargs in specs:
    if not kwargs['csv_path'].is_file():
      if args.only_available:
        print(f'Skipping {code}: {kwargs["csv_path"]} not found')
        continue
      raise FileNotFoundError(kwargs['csv_path'])
    studies[code] = evaluate_study(code, **kwargs)
    print(f"Scored {code}: {studies[code]['cases']} cases")

  report = {
    'primary_decel_mps2': PRIMARY_DECEL,
    'decels_mps2': list(DECELS),
    'total_cases': sum(s['cases'] for s in studies.values()),
    'studies': studies,
  }
  OUT.mkdir(parents=True, exist_ok=True)
  if set(studies) == {'C', 'E', 'S'}:
    (OUT / 'hybrid-125-report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    (OUT / 'hybrid-125-report.md').write_text(render_markdown(report))
    print(f"Wrote {OUT / 'hybrid-125-report.json'} and {OUT / 'hybrid-125-report.md'}")
  else:
    print(render_markdown(report))


if __name__ == '__main__':
  main()
