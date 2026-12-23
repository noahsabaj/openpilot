"""Choose 20 AV2 validation recordings with every ring camera, and fetch six moments from each. AV2 by Argo AI, CC BY-NC-SA 4.0.

  python holdout.py          the first set, in rings/
  python holdout.py extra    recordings that no earlier study used, in rings_extra/
"""

import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.feather as ft
from data import DATA, listing, pool
from openpilot.tools.surround_lab.av2 import AV_NAMES, prepare


def stamps(path):
  return ft.read_table(DATA / path, columns=['timestamp_ns'])['timestamp_ns'].to_numpy()


def cameras(rec):
  """Sorted exposure times of each ring camera."""
  return {n: np.asarray(sorted(int(Path(k).stem) for k in listing(f'{rec}sensors/cameras/{n}/') if k.endswith('.jpg'))) for n in AV_NAMES}


def nearest(times, targets):
  return times[np.argmin(abs(times[:, None] - targets), axis=0)]


def images(rec, ticks):
  return [f'{rec}sensors/cameras/{name}/{stamp}.jpg' for name, times in ticks.items() for stamp in times]


def save_alignment(folder, ticks):
  folder.mkdir(exist_ok=True, parents=True)
  front = ticks['ring_front_center']
  frames = [
    dict(index=j, relative_ms=round((t - front[0]) * 1e-6, 6), skew_ms={AV_NAMES[k]: round((v[j] - t) * 1e-6, 6) for k, v in ticks.items()})
    for j, t in enumerate(front)
  ]
  (folder / 'alignment.json').write_text(json.dumps({'anchor': 'FRONT', 'first_reference_ns': int(front[0]), 'frames': frames}, indent=2))


def plan(rec):
  labeled = np.unique(stamps(rec + 'annotations.feather'))
  sweeps = nearest(labeled, labeled[0] + np.arange(2, 13, 2, dtype=np.int64) * 1_000_000_000)
  ticks = {}
  for name, times in cameras(rec).items():
    if len(times) == 0:
      return None
    ticks[name] = nearest(times, sweeps)
    if np.max(abs(ticks[name] - sweeps)) > 26_000_000 or np.min(np.diff(ticks[name])) < 1:
      return None
  return ticks


def main(extra):
  out, seed = (Path('rings_extra'), 841104) if extra else (Path('rings'), 64109)
  used = list(json.loads(Path('selection.json').read_text()).values())
  if extra:
    used += [*json.loads(Path('rings/sample.json').read_text()).values(), *json.loads(Path('signals/selection.json').read_text()).values()]
    used += json.loads(Path('probe_v2/train_v2_meta.json').read_text())['clips']
  exclude = {x['record'] for x in used}
  valid = []
  for rec in sorted(set(Path('records.txt').read_text().splitlines()) - exclude):
    gaps = np.diff(stamps(rec + 'city_SE3_egovehicle.feather'))
    if gaps.max() <= 80_000_000 and gaps.min() > 0:
      valid.append(rec)
  order = np.random.default_rng(seed).permutation(valid).tolist()[:26]
  kept = [(rec, ticks) for rec, ticks in zip(order, pool(order, plan, n=4), strict=True) if ticks is not None][:20]
  assert len(kept) == 20
  sample = {}
  for i, (rec, ticks) in enumerate(kept, 1):
    save_alignment(out / f'R{i:02d}', ticks)
    sample[f'R{i:02d}'] = dict(record=rec, images=images(rec, ticks))
  (out / 'sample.json').write_text(json.dumps(sample, indent=2))
  fetch = [k for x in sample.values() for k in x['images']]
  print('selected', len(sample), len(fetch), flush=True)
  pool([f"{x['record']}calibration/{f}.feather" for x in sample.values() for f in ('intrinsics', 'egovehicle_SE3_sensor')])
  pool(fetch)
  for name, x in sample.items():
    prepare(DATA / x['record'], out / name / 'rig.json')
  print('ready', len(sample))


if __name__ == '__main__':
  main('extra' in sys.argv[1:])
