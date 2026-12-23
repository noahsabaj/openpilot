"""Extract frozen Springbok (16,384-d hidden + 64-d parsed + plan) for a stratified 125-clip
disjoint training subset from `train_v2_meta.json`, reusing any clips already in `train_springbok.npz`.

Uses 2 non-contending workers (1 CoreML + 1 CPU 6-thread) for ~5.0 s/clip effective throughput.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import onnxruntime as ort

ADV = Path(__file__).absolute().parents[1]
if str(ADV) not in sys.path:
  sys.path.insert(0, str(ADV))

from openpilot.selfdrive.modeld.parse_model_outputs import Parser

from study.extract_v2 import PROBE_V2, fetch_clip_packet_with_rgb, run_springbok_features
from study.probe_extract import _http_session

QUOTAS_SP = {
  'sig_stop': 30,
  'sig_move': 25,
  'stop': 25,
  'depart': 15,
  'hold_still': 10,
  'slowdown': 10,
  'cruise': 10,
}  # 125 clips total (100 train / 25 dev stratified across all 7 regimes)


def _worker(args):
  provider, threads, jobs = args
  cv2.setNumThreads(1)
  weights = Path(os.environ['MODELS'])
  o = ort.SessionOptions()
  o.intra_op_num_threads = threads
  o.inter_op_num_threads = 1
  o.log_severity_level = 3
  providers = [provider, 'CPUExecutionProvider'] if provider != 'CPUExecutionProvider' else ['CPUExecutionProvider']
  net = ort.InferenceSession(str(weights / 'big_driving_supercombo.onnx'), o, providers=providers)
  parser = Parser()
  sess = _http_session()

  out = []
  t0 = time.time()
  for k, (v2_idx, clip) in enumerate(jobs):
    pkt = fetch_clip_packet_with_rgb(sess, clip['record'], clip['t0'], exact_stamp=clip['stamp'])
    if pkt is None:
      continue
    sf = run_springbok_features(net, parser, pkt['frames'])
    out.append((v2_idx, clip, sf['sp_hidden'], sf['sp_parsed'], sf['sp_xy']))
    if (k + 1) % 10 == 0 or k + 1 == len(jobs):
      print(f'[{provider}] {k + 1}/{len(jobs)} done in {time.time() - t0:.1f}s', flush=True)
  return out


def main():
  t0 = time.time()
  v2_meta = json.loads((PROBE_V2 / 'train_v2_meta.json').read_text())
  sp_npz = PROBE_V2 / 'train_springbok.npz'
  sp_meta = PROBE_V2 / 'train_springbok_meta.json'

  done_rows = []
  done_arr = {k: [] for k in ('sp_hidden', 'sp_parsed', 'sp_xy', 'train_v2_idx')}
  if sp_npz.is_file() and sp_meta.is_file():
    done_rows = json.loads(sp_meta.read_text())['clips']
    z = np.load(sp_npz)
    for k in done_arr:
      done_arr[k] = list(z[k])
    print(f'Loaded {len(done_rows)} already-extracted Springbok train clips', flush=True)

  done_idx = {int(r['train_v2_idx']) for r in done_rows}
  counts = {k: sum(r['regime'] == k for r in done_rows) for k in QUOTAS_SP}

  todo = []
  for idx, clip in enumerate(v2_meta['clips']):
    reg = clip['regime']
    if idx in done_idx or reg not in QUOTAS_SP:
      continue
    if counts[reg] < QUOTAS_SP[reg]:
      todo.append((idx, clip))
      counts[reg] += 1

  print(f'Springbok train todo: {len(todo)} new clips (target total {len(done_rows) + len(todo)}, counts={counts})', flush=True)
  if todo:
    # Split 58% to CoreML (~8.7s/clip) and 42% to CPU 6-thread (~11.9s/clip) so both finish together!
    cut = int(round(len(todo) * 0.58))
    batches = [
      ('CoreMLExecutionProvider', 4, todo[:cut]),
      ('CPUExecutionProvider', 6, todo[cut:]),
    ]
    with ProcessPoolExecutor(max_workers=2) as pool:
      for res_list in pool.map(_worker, batches):
        for v2_idx, clip, h, p, xy_arr in res_list:
          done_arr['sp_hidden'].append(h)
          done_arr['sp_parsed'].append(p)
          done_arr['sp_xy'].append(xy_arr)
          done_arr['train_v2_idx'].append(np.int32(v2_idx))
          done_rows.append({**clip, 'train_v2_idx': int(v2_idx)})

  # Sort cleanly by train_v2_idx for reproducibility.
  order = np.argsort(done_arr['train_v2_idx'])
  sorted_arr = {k: np.asarray([done_arr[k][i] for i in order]) for k in done_arr}
  sorted_rows = [done_rows[i] for i in order]
  final_counts = {k: sum(r['regime'] == k for r in sorted_rows) for k in QUOTAS_SP}

  np.savez_compressed(sp_npz, **sorted_arr)
  sp_meta.write_text(json.dumps({'quotas': QUOTAS_SP, 'counts': final_counts, 'total': len(sorted_rows), 'clips': sorted_rows}, indent=2) + '\n')
  print(f'DONE Springbok train: {len(sorted_rows)} clips ({final_counts}) in {time.time() - t0:.1f}s', flush=True)


if __name__ == '__main__':
  main()
