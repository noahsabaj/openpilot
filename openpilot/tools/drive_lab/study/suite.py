"""Shared scoring for the recorded studies C, E and S: cases, braking, metrics and report tables."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from openpilot.tools.trajectory_lab.challenge import signal_tests
from openpilot.tools.trajectory_lab.compare import HORIZONS, metrics, summarize, xy
from openpilot.tools.trajectory_lab.events import Scene

ADV = Path(__file__).absolute().parents[1]
OUT = ADV / '../../outputs/Drive-Lab/results'
FOLDERS = {'C': ADV / 'bench', 'E': ADV / 'study', 'S': ADV / 'study/signals'}
GROUPS = {
  'C': ('fixed', 'enriched'),
  'E': ('stop', 'stopped_car', 'red_light', 'depart', 'green_light', 'conflict', 'control'),
  'S': ('stop', 'red_light', 'move', 'green_approach'),
}
PASSES = ('stop', 'stop_3m', 'stop_7m', 'depart', 'clear', 'progress', 'clear_and_progress')


def trajectories(code):
  """The recorded path and every forecast for each case of one study."""
  return json.loads((FOLDERS[code] / 'results/trajectories.json').read_text())


def sealed(case):
  """The sealed input frames of one case. Its first letter names the study."""
  return FOLDERS[case[0]] / f'task/sealed/{case}.npy'


def cases(code):
  """The scored cases of one study, and the surrounding actors of each. C has no actor labels."""
  folder = FOLDERS[code]
  trajs = trajectories(code)
  if code == 'C':
    return trajs, {}
  roles = json.loads((folder / 'selection.json').read_text())
  index = json.loads((folder / 'task/sealed/index.json').read_text())
  actors = {}
  for t in trajs:
    scene = Scene((ADV / 'study/raw' / roles[t['case']]['record']).resolve())
    actors[t['case']] = scene.actors(scene.seconds(index[t['case']]['stamp']))
  return trajs, actors


def forecasts(t):
  return {name: xy(t['forecasts'][name]) for name in ('Scarab', 'Springbok')}


def brake(path, decel, floor=0.0):
  """Slow down along the path's own shape, to a stop or to a floor speed."""
  pts = np.vstack(([0.0, 0.0], path))
  steps = np.linalg.norm(np.diff(pts, axis=0), axis=1)
  arc = np.r_[0.0, np.cumsum(steps)]
  v0 = float(steps[0])
  slowing = np.minimum(HORIZONS, (v0 - floor) / decel)
  reach = np.minimum(arc[1:], v0 * slowing - 0.5 * decel * slowing * slowing + floor * (HORIZONS - slowing))
  return np.column_stack([np.interp(reach, arc, pts[:, i]) for i in (0, 1)])


def score_path(path, truth, actors=None):
  row = metrics(path, truth)
  still = float(np.linalg.norm(path[4] - path[3])) <= 1.0
  row['predicted_still'] = still
  row['stop'] = still and float(np.linalg.norm(path[4] - truth[4])) <= 5.0
  if actors is not None:
    row.update(signal_tests(path, truth, actors))
  row['end_dx_m'] = float(path[4, 0] - truth[4, 0])
  return row


def summarize_group(rows, passes=PASSES):
  s = summarize(rows)
  for k in ('predicted_still', *passes):
    if k in rows[0]:
      s[k] = sum(r[k] for r in rows)
  s['median_end_dx_m'] = round(float(np.median([r['end_dx_m'] for r in rows])), 3)
  return s


def score(trajs, actors, predict, groups, summary=summarize_group):
  """Score every model that `predict` returns for a case, by group of cases."""
  rows = []
  for t in trajs:
    truth = xy(t['observed'])
    labels = (t['panel'], t.get('subtype', ''))
    rows += [(labels, name, score_path(path, truth, actors.get(t['case']))) for name, path in predict(t).items()]
  names = list(dict.fromkeys(name for _, name, _ in rows))
  present = [g for g in groups if any(g in labels for labels, _, _ in rows)]
  return {g: {name: summary([r for labels, n, r in rows if n == name and g in labels]) for name in names} for g in present}


def tables(code, groups, level='###'):
  """Markdown tables, one per group."""
  lines = []
  for g, models in groups.items():
    first = next(iter(models.values()))
    extra = 'clear_and_progress' in first
    lines += [
      f"{level} `{code}/{g}` (`n={first['n']}`)",
      '',
      '| Model | ADE | 1 s err | 5 s err | `still` | `stop` (≤5 m) |' + (' `depart` | `clear+prog` |' if extra else '') + ' med dx |',
      '|---' + '|---:' * (8 if extra else 6) + '|',
    ]
    for name, v in models.items():
      counts = ('predicted_still', 'stop', *(('depart', 'clear_and_progress') if extra else ()))
      lines.append(
        f"| {name} | {v['ade_m']:.2f} m | {v['one_second_m']:.2f} m | {v['endpoint_m']:.2f} m | "
        + ''.join(f"{v[k]}/{v['n']} | " for k in counts)
        + f"{v['median_end_dx_m']:+.2f} m |"
      )
    lines.append('')
  return lines


def save(path, text):
  """Every report file goes through here, so that experiments.verify_reports can compare instead of writing."""
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(text)
  print('Wrote', path, flush=True)


def write(name, report, markdown, out=None):
  out = OUT if out is None else out
  save(out / f'{name}.json', json.dumps(report, indent=2, allow_nan=False) + '\n')
  save(out / f'{name}.md', '\n'.join(markdown))
