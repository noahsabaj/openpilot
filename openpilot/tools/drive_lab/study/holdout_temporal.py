"""Collect contiguous windows on precisely the same recordings as `holdout.py extra`. AV2 by Argo AI, CC BY-NC-SA 4.0."""

import json
from pathlib import Path

import numpy as np
from data import DATA, pool
from holdout import cameras, images, nearest, save_alignment, stamps
from openpilot.tools.surround_lab.av2 import prepare

out = Path('rings_continuous')
source = json.loads(Path('rings_extra/sample.json').read_text())


def window(key):
  rec = source[key]['record']
  times = np.unique(stamps(rec + 'annotations.feather'))
  found = {role: nearest(t, times) for role, t in cameras(rec).items()}
  allowed = np.all([abs(t - times) <= 26_000_000 for t in found.values()], axis=0)
  starts = [i for i in range(len(times) - 24) if all(allowed[i : i + 25]) and max(np.diff(times[i : i + 25])) < 130_000_000]
  if not starts:
    raise ValueError('no suitable window for ' + key)
  start = min(starts, key=lambda i: abs(i - 50))
  ticks = {k: v[start : start + 25] for k, v in found.items()}
  if any(np.min(np.diff(v)) < 1 for v in ticks.values()):
    raise ValueError('repeated camera frame')
  save_alignment(out / key, ticks)
  return dict(record=rec, images=images(rec, ticks))


if __name__ == '__main__':
  windows = dict(zip(source, pool(list(source), window, 4), strict=True))
  (out / 'sample.json').write_text(json.dumps(windows, indent=2))
  fetch = [k for w in windows.values() for k in w['images']]
  print('planned', len(windows), len(fetch), flush=True)
  pool(fetch)
  for name, s in windows.items():
    prepare(DATA / s['record'], out / name / 'rig.json')
  print('ready', len(windows))
