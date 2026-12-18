"""Run a fixed set of local, disjoint AV2 camera samples and pool deduplicated observations."""

import argparse
import json
import re
from pathlib import Path
import numpy as np
from .detector import run, YOLOX_S_SHA256
from .av2_score import experiment, summary
from .rig import require


def combine(results):
  merged = []
  counts = []
  record_totals = {}
  for name, x in results.items():
    a = x['summary']['all']
    nums = [a['layouts'][cs]['matched'] for cs in ('center', 'forward_three', 'forward_plus_rear', 'all_seven')]
    counts.append([*nums, a['n']])
    record_totals[name] = {'n': a['n'], 'matches': nums, 'sweeps': x['sweeps'], 'tracks': x['tracks']}
    for item in x['items']:
      merged.append({**item, 'id': name + '-' + str(item['id'])})
  require(len(results) > 0 and len(merged) > 0, 'empty study')
  groups = {tag: summary([item for item in merged if tag in ('all', item['tag'])]) for tag in ('all', 'vehicle', 'person')}
  a = np.asarray(counts)
  require(np.all(np.diff(a, axis=1) >= 0), 'non-nested layouts')
  rng = np.random.default_rng(357)
  draws = rng.integers(len(a), size=(10000, len(a)))
  pooled = a[draws].sum(axis=1)
  good = pooled[:, 4] > 0
  intervals = {}
  for title, i, j in [('rear_pair', 1, 2), ('side_pair', 2, 3), ('sides_and_rear', 1, 3)]:
    sims = 100.0 * (pooled[good, j] - pooled[good, i]) / pooled[good, 4]
    intervals[title] = {
      'gain_pp': float(100 * (a[:, j] - a[:, i]).sum() / a[:, 4].sum()),
      'gains_in': int((a[:, j] > a[:, i]).sum()),
      'recording_bootstrap_95_pp': np.quantile(sims, [0.025, 0.975]).tolist(),
    }
  return {
    'records': len(results),
    'sweeps': sum(r['sweeps'] for r in results.values()),
    'tracks': len({x['id'] for x in merged}),
    'max_sweep_offset_ms': max(r['max_sweep_offset_ms'] for r in results.values()),
    'summary': groups,
    'increments': intervals,
    'by_record': record_totals,
    'model_sha256': YOLOX_S_SHA256,
  }


def study(manifest, raw, weights, output, *, threads=2):
  roster = json.loads(manifest.read_text())
  require(len({x['record'] for x in roster.values()}) == len(roster), 'repeated record')
  output.mkdir(parents=True, exist_ok=True)
  totals = {}
  for name, item in sorted(roster.items()):
    require(re.fullmatch(r'R[0-9]{2}', name), 'bad code')
    root = (raw / item['record']).resolve()
    require(root.is_relative_to(raw.resolve()), 'bad recording path')
    spec = manifest.parent / name
    result = output / name
    result.mkdir(exist_ok=True)
    boxes = result / 'boxes.json'
    run(spec / 'rig.json', root, spec / 'alignment.json', weights, boxes, threads=threads)
    metrics = experiment(root, spec / 'rig.json', json.loads(boxes.read_text()))
    require(metrics['sweeps'] == len(json.loads((spec / 'alignment.json').read_text())['frames']), 'incomplete timing match')
    (result / 'matches.json').write_text(json.dumps(metrics, allow_nan=False, separators=(',', ':')) + '\n')
    totals[name] = metrics
    print(name, metrics['sweeps'], 'aligned sweeps', flush=True)
  (output / 'summary.json').write_text(json.dumps(combine(totals), indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
  p = argparse.ArgumentParser(description=__doc__)
  for a in ('manifest', 'raw', 'weights', 'out'):
    p.add_argument(a, type=Path)
  p.add_argument('--threads', type=int, default=2)
  args = p.parse_args()
  study(args.manifest, args.raw, args.weights, args.out, threads=args.threads)
