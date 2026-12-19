"""Extract frozen Springbok (16,384-d hidden + 64-d parsed + plan) for all 125 frozen test cases (C, E, S).

Verifies bit-match (<1e-3 m) against stored trajectories.json Springbok forecasts.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time

import numpy as np

ADV = Path(__file__).resolve().parents[1]
if str(ADV) not in sys.path:
  sys.path.insert(0, str(ADV))

from openpilot.selfdrive.modeld.parse_model_outputs import Parser
from openpilot.tools.trajectory_lab.compare import xy

from study.extract_v2 import PROBE_V2, run_springbok_features, springbok_session


def main():
  PROBE_V2.mkdir(parents=True, exist_ok=True)
  out_npz = PROBE_V2 / 'test_springbok.npz'
  out_meta = PROBE_V2 / 'test_springbok_meta.json'
  if out_npz.is_file() and out_meta.is_file():
    print('Springbok test features already cached:', out_npz, flush=True)
    return

  weights = Path(os.environ['MODELS'])
  net = springbok_session(weights)
  parser = Parser()

  specs = [
    ('C', ADV / 'bench/results/trajectories.json', ADV / 'bench/task/sealed'),
    ('E', ADV / 'study/results/trajectories.json', ADV / 'study/task/sealed'),
    ('S', ADV / 'study/signals/results/trajectories.json', ADV / 'study/signals/task/sealed'),
  ]
  rows = []
  arrs = {'sp_hidden': [], 'sp_parsed': [], 'sp_xy': []}
  max_diff = 0.0
  t0 = time.time()
  for code, traj_p, sealed_dir in specs:
    trajs = json.loads(traj_p.read_text())
    for item in trajs:
      cid = item['case']
      pairs = np.load(sealed_dir / f'{cid}.npy', allow_pickle=False, mmap_mode='r')
      sf = run_springbok_features(net, parser, pairs)
      stored = xy(item['forecasts']['Springbok'])
      diff = float(np.max(np.abs(sf['sp_xy'] - stored)))
      max_diff = max(max_diff, diff)
      assert diff < 1e-3, f'{cid}: Springbok mismatch {diff}'
      for k in arrs:
        arrs[k].append(sf[k])
      rows.append({'study': code, 'case': cid, 'panel': item['panel'], 'subtype': item.get('subtype', '')})
      if len(rows) % 15 == 0:
        print(f'Springbok test {len(rows)}/125 in {time.time() - t0:.1f}s (max_diff={max_diff:.2e}m)', flush=True)

  np.savez_compressed(out_npz, **{k: np.stack(v) for k, v in arrs.items()})
  out_meta.write_text(json.dumps({'count': len(rows), 'max_diff_m': max_diff, 'cases': rows}, indent=2) + '\n')
  print(f'DONE Springbok test: {len(rows)} cases in {time.time() - t0:.1f}s (max_diff={max_diff:.2e}m)', flush=True)


if __name__ == '__main__':
  main()
