"""Five-second position forecasting from past-only road imagery. No hardware or actuation."""

from __future__ import annotations
import argparse
import csv
from datetime import date
import json
import re
from pathlib import Path
import numpy as np
from openpilot.common.transformations.orientation import rot_from_euler
from openpilot.selfdrive.modeld.constants import ModelConstants as C
from .packets import check, digest

HORIZONS = np.arange(1.0, 6.0)
MODELS = {
  "Scarab": ("driving_supercombo.onnx", "962396e7909556af6a9c7bfb7ad6db01a8d2c8da0760379eb71efda004cb3548"),
  "Springbok": ("big_driving_supercombo.onnx", "833d8f965c5db6dcfdf4ef6a5ac29e1470283b3e10bb6c0fd9094c3cca5b6432"),
}
BASELINE = "Measured-speed baseline"


def xy(arr):
  check(np.asarray(arr).dtype.kind in 'iuf', 'positions must be numeric')
  x = np.asarray(arr, dtype=float)
  check(x.shape == (5, 2) and np.isfinite(x).all() and np.max(np.abs(x)) < 1000, 'expect five finite xy pairs in metres')
  return x


def positions(times, speeds, angular):
  """Trapezoidal speed and yaw-rate integration. Heading increases clockwise."""
  times, speeds, angular = [np.asarray(x, dtype=float) for x in (times, speeds, angular)]
  check(times.ndim == 1 and times.shape == speeds.shape == angular.shape and np.isfinite(times).all(), 'invalid reference')
  check(len(times) >= 2 and np.all(np.diff(times) > 0) and times[0] == 0 and times[-1] >= 5, 'bad reference time')
  check(len(speeds) == len(angular) == len(times) and np.isfinite(speeds).all() and np.isfinite(angular).all(), 'bad samples')
  dt = np.diff(times)
  angles = np.r_[0, np.cumsum(0.5 * (angular[1:] + angular[:-1]) * dt)]
  v = speeds[:, None] * np.column_stack((np.cos(angles), np.sin(angles)))
  delta = 0.5 * (v[:-1] + v[1:]) * dt[:, None]
  pos = np.vstack((np.zeros(2), np.cumsum(delta, axis=0)))
  return xy(np.column_stack([np.interp(HORIZONS, times, c) for c in pos.T]))


def reference(meta, j):
  t = meta['t'][j]
  q = np.arange(501) * 0.01
  samples = meta['state']
  g = meta['gyro']
  check(samples[0, 0] <= t and samples[-1, 0] >= t + 5 and g[0, 0] <= t and g[-1, 0] >= t + 5, 'extrapolation')
  v = np.interp(t + q, *samples.T).clip(min=0.0)
  # device_from_calib transforms column vectors. The inverse is its transpose.
  yaw = g[:, 1:] @ rot_from_euler(meta['rpy'][j])[:, 2]
  yawr = np.interp(t + q, g[:, 0], yaw)
  speed_at_start = samples[np.searchsorted(samples[:, 0], t, side='right') - 1, 1]
  base = np.column_stack([np.maximum(0.0, speed_at_start) * HORIZONS, np.zeros(5)])
  return positions(q, v, yawr), base


def validate_manifest(manifest):
  check(isinstance(manifest, dict) and bool(manifest), 'missing cases')
  check(all(re.fullmatch(r'[CES][0-9]{2}', k) and isinstance(v, str) and re.fullmatch('[a-f0-9]{64}', v) for k, v in manifest.items()), 'invalid card manifest')
  return manifest


def read_entry(p, manifest):
  validate_manifest(manifest)
  rows = {}
  for line in p.read_text().splitlines():
    r = json.loads(line)
    k = r['case']
    check(k in manifest and k not in rows, 'extra or duplicate case')
    check(r['card_sha256'] == manifest[k], 'wrong stimulus hash')
    rows[k] = xy(r['xy'])
  check(set(rows) == set(manifest), 'incomplete submission')
  return rows


def answers(sheets):
  """Digests of the case index and the recorded motion it is scored against."""
  index = sheets / 'sealed/index.json'
  sources = sorted({item['source'] for item in json.loads(index.read_text()).values()})
  return {'index': digest(index), 'references': {name: digest(sheets / 'sealed' / (name + '.npz')) for name in sources}}


def build_lock(sheets, response):
  return {
    'submission': digest(response),
    'cards': digest(sheets / 'card-manifest.json'),
    'protocol': digest(Path(__file__).with_name('protocol.json')),
    'cases': len(json.loads((sheets / 'card-manifest.json').read_text())),
  }


def read_sealed(sheets, response):
  manifest = validate_manifest(json.loads((sheets / 'card-manifest.json').read_text()))
  for k, h in manifest.items():
    check(digest(sheets / 'cards' / (k + '.jpg')) == h, 'modified card')
  return read_entry(response, manifest)


def write_once(path, data):
  with path.open('x') as f:
    json.dump(data, f, indent=2)
    f.write('\n')
  return data


def freeze(sheets, response, receipt):
  read_sealed(sheets, response)
  return write_once(receipt, {**build_lock(sheets, response), **answers(sheets)})


def addendum_path(receipt):
  return receipt.with_name(receipt.stem + '-addendum.json')


def verify(sheets, response, receipt):
  lock = json.loads(receipt.read_text())
  for k, value in build_lock(sheets, response).items():
    check(lock[k] == value, 'changed ' + k)
  # The first receipt did not cover the answers. A dated addendum beside it does.
  extra = addendum_path(receipt)
  if 'index' not in lock and extra.is_file():
    lock = json.loads(extra.read_text())
    check(lock['receipt'] == digest(receipt), 'addendum belongs to another receipt')
  if 'index' in lock:
    check(lock['index'] == digest(sheets / 'sealed/index.json'), 'changed case index')
    check(lock['references'] == answers(sheets)['references'], 'changed motion reference')
  return read_sealed(sheets, response)


def append_answers(sheets, response, receipt):
  """Cover the answers of an older receipt from today on. The receipt itself stays as it is."""
  verify(sheets, response, receipt)
  check('index' not in json.loads(receipt.read_text()), 'the receipt already covers the answers')
  note = 'Recorded after scoring, not at sealing. It shows changes to the answers from this date on only.'
  return write_once(addendum_path(receipt), {'receipt': digest(receipt), 'recorded': date.today().isoformat(), 'note': note, **answers(sheets)})


def session(weights, name, threads=6):
  import onnxruntime as ort

  fn, h = MODELS[name]
  p = weights / fn
  check(digest(p) == h, 'unexpected model digest')
  o = ort.SessionOptions()
  o.intra_op_num_threads = threads
  o.inter_op_num_threads = 1
  o.log_severity_level = 3
  return ort.InferenceSession(str(p), o, providers=['CPUExecutionProvider'])


def forecast(s, pairs):
  check(pairs.shape == (41, 2, 6, 128, 256) and pairs.dtype == np.uint8, 'missing or malformed image sequence')
  feed = {v.name: np.zeros(v.shape, np.float32 if v.type == 'tensor(float)' else np.uint8) for v in s.get_inputs()}
  feed['traffic_convention'][0, 0] = 1.0
  feed['action_t'][:] = (0.5, 0.525)
  idx = [v.name for v in s.get_outputs()]
  check(set(idx) == {'outputs', 'next_state_img_q', 'next_state_desire_q', 'next_state_feat_q'}, 'state mismatch')
  for i in range(len(pairs)):
    feed['new_img'] = pairs[i]
    out = s.run(None, feed)
    for n, v in zip(idx, out, strict=True):
      check(np.isfinite(v).all(), 'nonfinite inference')
      if n.startswith('next_'):
        feed[n[5:]] = v
  # ONNX metadata plan slice starts at 917. The first 495 entries are means, followed by scales.
  plan = out[idx.index('outputs')][0, 917:1412].reshape(33, 15)
  return xy(np.column_stack([np.interp(HORIZONS, C.T_IDXS, c) for c in plan[:, :2].T]))


def metrics(guess, truth):
  err = xy(guess) - xy(truth)
  d = np.linalg.norm(err, axis=1)

  def slow(p):
    lengths = np.linalg.norm(np.diff(np.vstack(([0.0, 0.0], p)), axis=0), axis=1)
    return bool(lengths[0] - lengths[-1] >= 2.0)

  return {
    'ade_m': float(d.mean()),
    'endpoint_m': float(d[-1]),
    'one_second_m': float(d[0]),
    'forward_mae_m': float(np.abs(err[:, 0]).mean()),
    'lateral_mae_m': float(np.abs(err[:, 1]).mean()),
    'slowing_pred': slow(guess),
    'slowing_observed': slow(truth),
  }


def summarize(rows):
  n = len(rows)
  out = {'n': n}
  check(n > 0, 'empty panel')
  for key in ('ade_m', 'endpoint_m', 'one_second_m', 'forward_mae_m', 'lateral_mae_m'):
    values = [r[key] for r in rows]
    out[key] = float(np.mean(values))
    if key == 'ade_m':
      out['median_ade_m'] = float(np.median(values))
  for k, a, b in [('tp', True, True), ('fp', True, False), ('tn', False, False), ('fn', False, True)]:
    out[k] = sum(r['slowing_pred'] == a and r['slowing_observed'] == b for r in rows)
  return out


def paired(rows, a, b, draws=10000):
  pairs = {}
  for r in rows:
    pairs.setdefault(r['source'], {}).setdefault(r['case'], {})[r['model']] = r['ade_m']
  diffs = np.array([np.mean([v[a] - v[b] for v in d.values()]) for d in pairs.values()])
  rng = np.random.default_rng(298)
  sims = rng.choice(diffs, (draws, len(diffs)), replace=True).mean(axis=1)
  return {
    'first': a,
    'second': b,
    'mean_ade_delta_m': float(diffs.mean()),
    'cluster_bootstrap_95_m': np.quantile(sims, [0.025, 0.975]).tolist(),
    'recordings': len(diffs),
  }


def run_models(weights, cases, out, threads=6):
  """Forecast every case with each network. `cases` maps a case code to its .npy file."""
  for name in MODELS:
    net = session(weights, name, threads)
    results = {}
    for i, (code, p) in enumerate(sorted(cases.items())):
      results[code] = forecast(net, np.load(p, mmap_mode='r', allow_pickle=False)).tolist()
      if (i + 1) % 4 == 0:
        print(name, i + 1, 'cases', flush=True)
    (out / (name + '.json')).write_text(json.dumps(results, indent=2, allow_nan=False) + '\n')
    del net


def write_report(out, rows, details, scores):
  with (out / 'cases.csv').open('w', newline='') as f:
    writer = csv.DictWriter(f, list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
  for name, content in [('scores', scores), ('trajectories', details)]:
    (out / (name + '.json')).write_text(json.dumps(content, indent=2, allow_nan=False) + '\n')


def export(task, out, external, chat_name):
  idx = json.loads((task / 'sealed/index.json').read_text())
  rows = []
  check(chat_name not in (*MODELS, BASELINE) and chat_name.strip(), 'nonunique or empty entrant')
  models = {chat_name: external}
  for name in MODELS:
    models[name] = json.loads((out / (name + '.json')).read_text())
  check(all(set(x) == set(idx) for x in models.values()), 'case mismatch')
  details = []
  for k, item in sorted(idx.items()):
    check(re.fullmatch('[a-zA-Z0-9]+', item['source']) and item['panel'] in ('fixed', 'enriched'), 'invalid source or panel')
    with np.load(task / 'sealed' / (item['source'] + '.npz'), allow_pickle=False) as m:
      truth, base = reference(m, item['anchor'])
    check(item['card_sha256'] == digest(task / 'cards' / (k + '.jpg')), 'identity mismatch')
    forecasts = {name: xy(p[k]) for name, p in models.items()}
    forecasts[BASELINE] = base
    rec = {'case': k, 'panel': item['panel'], 'source': item['source'], 'frame': int(item['anchor'])}
    details.append({**rec, 'card_sha256': item['card_sha256'], 'observed': truth.tolist(), 'forecasts': {n: v.tolist() for n, v in forecasts.items()}})
    for name, v in forecasts.items():
      rows.append({**rec, 'model': name, **metrics(v, truth)})
  report = {}
  for panel in ('fixed', 'enriched'):
    active = [r for r in rows if r['panel'] == panel]
    report[panel] = {
      'metrics': {n: summarize([r for r in active if r['model'] == n]) for n in list(models) + [BASELINE]},
      'paired': [paired(active, chat_name, m) for m in MODELS] + [paired(active, *list(MODELS))],
    }
  write_report(out, rows, details, report)


def evaluate(task, entry, receipt, weights, out, chat_name):
  external = verify(task, entry, receipt)
  check(chat_name not in (*MODELS, BASELINE), 'nonunique entrant')
  index = json.loads((task / 'sealed/index.json').read_text())
  check(set(index) == set(external), 'sample mismatch')
  cases = {code: task / 'sealed' / (code + '.npy') for code in index}
  for code, v in index.items():
    check(v['card_sha256'] == digest(task / 'cards' / (code + '.jpg')) and v['paired_sha256'] == digest(cases[code]), 'stimulus mismatch')
  out.mkdir(parents=True, exist_ok=True)
  run_models(weights, cases, out)
  export(task, out, external, chat_name)


if __name__ == '__main__':
  a = argparse.ArgumentParser(description=__doc__)
  a.add_argument('stage', choices=['seal', 'addendum', 'evaluate', 'rescore'])
  a.add_argument('task', type=Path)
  a.add_argument('entry', type=Path)
  a.add_argument('receipt', type=Path)
  a.add_argument('--out', type=Path)
  a.add_argument('--weights', type=Path)
  a.add_argument('--name', default='ChatGPT session')
  args = a.parse_args()
  if args.stage in ('evaluate', 'rescore') and args.out is None:
    a.error('--out is required for scoring')
  if args.stage == 'evaluate' and args.weights is None:
    a.error('--weights is required for evaluation')
  if args.stage == 'seal':
    print(freeze(args.task, args.entry, args.receipt))
  elif args.stage == 'addendum':
    print(json.dumps(append_answers(args.task, args.entry, args.receipt), indent=2))
  elif args.stage == 'evaluate':
    evaluate(args.task, args.entry, args.receipt, args.weights, args.out, args.name)
  else:
    export(args.task, args.out, verify(args.task, args.entry, args.receipt), args.name)
