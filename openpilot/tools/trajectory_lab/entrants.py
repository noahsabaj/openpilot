"""Split images from scoring data, and validate predictions from an external tool.

The exported packet is for offline use. This tool makes no API calls.
"""

from __future__ import annotations
import argparse
import csv
import json
import shutil
from pathlib import Path
import numpy as np
from .compare import xy, read_entry, metrics, summarize, paired, validate_manifest
from .packets import check, digest

COLUMNS = ['case'] + [f'{axis}{h}_m' for h in range(1, 6) for axis in ('x', 'y')]
PROMPT = """# Image-only trajectory forecast

Each JPEG contains five rows from one driving scene in chronological order. The left column shows the narrow
forward view. The right shows the wide forward view. Rows are approximately 0.5 seconds apart, ending at t = 0.
The camera car travels in right-hand traffic.

Predict the camera car's recorded path over the next 5 seconds. Return its *cumulative* position in metres at t =
1, 2, 3, 4, 5 seconds. The origin is its current position. Keep the axes fixed at the current heading. Positive x
means forward, positive y means right. Negative y means left. A stationary forecast stays at the same location.
The vehicle can slow, speed up or turn.

Use only the supplied pixels. No map, telemetry, external lookup or other model outputs. Predict the observed
motion as best you can. Do not provide driving instructions. This is a recorded, open-loop forecasting task.

Return a CSV with the header in template.csv, all cases once and ten finite numeric coordinates per row. Use
decimals with a period. No commentary. Do not open the answer or evaluation files before saving your predictions.

If evaluating a context-limited model, use ascending case order, one independent call per image when possible.
Record the model, date, sampling settings and protocol. Do not retry based on the scores. Public test footage may
appear in model training sets. Do not republish the images or upload identifiable footage without authorization.
"""


def make_pack(task, dest):
  manifest = json.loads((task / 'card-manifest.json').read_text())
  validate_manifest(manifest)
  check(all(len(k) == 3 and k[0] in 'CES' and k[1:].isdigit() for k in manifest), 'bad case key')
  check(all(digest(task / 'cards' / (k + '.jpg')) == h for k, h in manifest.items()), 'card mismatch')
  dest.mkdir(parents=True, exist_ok=False)
  (dest / 'cards').mkdir()
  for code in sorted(manifest):
    shutil.copyfile(task / 'cards' / (code + '.jpg'), dest / 'cards' / (code + '.jpg'))
  shutil.copyfile(task / 'card-manifest.json', dest / 'card-manifest.json')
  (dest / 'PROMPT.md').write_text(PROMPT)
  with (dest / 'template.csv').open('w', newline='') as f:
    w = csv.writer(f)
    w.writerow(COLUMNS)
    for k in sorted(manifest):
      w.writerow([k] + [''] * 10)


def convert(csvfile, pack, dest):
  manifest = json.loads((pack / 'card-manifest.json').read_text())
  validate_manifest(manifest)
  check(all(digest(pack / 'cards' / (k + '.jpg')) == h for k, h in manifest.items()), 'card mismatch')
  entries = {}
  with csvfile.open(encoding='utf-8-sig', newline='') as f:
    rows = csv.reader(f)
    check(next(rows, []) == COLUMNS, 'wrong CSV columns')
    for row in rows:
      check(len(row) == len(COLUMNS), 'wrong number of values')
      k = row[0]
      check(k in manifest and k not in entries, 'unknown or duplicate case')
      entries[k] = xy(np.asarray(row[1:], float).reshape(5, 2))
  check(entries.keys() == manifest.keys(), 'incomplete submission')
  with dest.open('x') as f:
    for k, v in sorted(entries.items()):
      f.write(json.dumps({'case': k, 'card_sha256': manifest[k], 'xy': v.tolist()}) + '\n')


def additional(truth, entry, pack, name):
  verify = json.loads((pack / 'card-manifest.json').read_text())
  cases = json.loads(truth.read_text())
  check(isinstance(name, str) and 0 < len(name.strip()) <= 70, 'name required')
  check(len(cases) == len(verify) and {c['case'] for c in cases} == verify.keys(), 'case mismatch')
  validate_manifest(verify)
  check(all(digest(pack / 'cards' / (k + '.jpg')) == h for k, h in verify.items()), 'card mismatch')
  forecasts = read_entry(entry, verify)
  out = {}
  for panel in sorted({case['panel'] for case in cases}):
    rows = []
    for case in cases:
      if case['panel'] != panel:
        continue
      check(name not in case['forecasts'], 'duplicate model name')
      check(case['card_sha256'] == verify[case['case']], 'wrong image set')
      for key, guess in {**case['forecasts'], name: forecasts[case['case']]}.items():
        rows.append({'source': case['source'], 'case': case['case'], 'model': key, **metrics(guess, case['observed'])})
    out[panel] = {'metrics': summarize([x for x in rows if x['model'] == name]), 'paired': [paired(rows, name, m) for m in ('Scarab', 'Springbok')]}
  return {'model': name, 'entry_sha256': digest(entry), 'scores': out}


if __name__ == '__main__':
  p = argparse.ArgumentParser(description=__doc__)
  cmds = p.add_subparsers(dest='cmd', required=True)
  q = cmds.add_parser('pack')
  q.add_argument('task', type=Path)
  q.add_argument('destination', type=Path)
  q = cmds.add_parser('import')
  q.add_argument('csv', type=Path)
  q.add_argument('pack', type=Path)
  q.add_argument('entry', type=Path)
  q = cmds.add_parser('score')
  q.add_argument('trajectories', type=Path)
  q.add_argument('entry', type=Path)
  q.add_argument('pack', type=Path)
  q.add_argument('name')
  a = p.parse_args()
  if a.cmd == 'pack':
    make_pack(a.task, a.destination)
  if a.cmd == 'import':
    convert(a.csv, a.pack, a.entry)
  if a.cmd == 'score':
    print(json.dumps(additional(a.trajectories, a.entry, a.pack, a.name), indent=2))
