"""Freeze and score an open-loop, labeled Argoverse 2 challenge without a vehicle."""

import argparse
import csv
import json
from pathlib import Path
import numpy as np
from .compare import BASELINE, MODELS, forecast, metrics, read_entry, session, summarize, validate_manifest, xy
from .events import Scene
from .packets import check, digest

CHAT = 'ChatGPT session'
STILL = 'Stationary baseline'
EVENT_PLAN = Path(__file__).with_name('events_protocol.json')


def verify(root, entry, receipt, *, seal=False):
  task = root / 'task'
  images = validate_manifest(json.loads((task / 'card-manifest.json').read_text()))
  predictions = read_entry(entry, images)
  prefix = {x[0] for x in images}
  check(prefix in ({'S'}, {'E'}), 'mixed event sets')
  protocol = EVENT_PLAN if prefix == {'E'} else EVENT_PLAN.with_name('signals_protocol.json')
  index = json.loads((task / 'sealed/index.json').read_text())
  selection = json.loads((root / 'selection.json').read_text())
  check(set(selection) == set(images) == set(index), 'stimulus list changed')
  check(len({s['record'] for s in selection.values()}) == len(selection), 'correlated event cases')
  for k, h in images.items():
    check(index[k]['card_sha256'] == h == digest(task / 'cards' / (k + '.jpg')), 'wrong picture')
    check(index[k]['paired_sha256'] == digest(task / 'sealed' / (k + '.npy')), 'wrong paired frames')
  lock = {
    'submission': digest(entry),
    'cards': digest(task / 'card-manifest.json'),
    'index': digest(task / 'sealed/index.json'),
    'protocol': digest(protocol),
    'selection': digest(root / 'selection.json'),
    'cases': len(images),
  }
  if seal:
    with receipt.open('x') as f:
      json.dump(lock, f, indent=2)
      f.write('\n')
  else:
    check(lock == json.loads(receipt.read_text()), 'invalid receipt')
  return predictions


def run(root, weights, results, entry, receipt, threads):
  guesses = verify(root, entry, receipt)
  results.mkdir(parents=True, exist_ok=True)
  for name in MODELS:
    net = session(weights, name, threads)
    votes = {}
    for i, k in enumerate(sorted(guesses)):
      p = root / 'task' / 'sealed' / (k + '.npy')
      votes[k] = forecast(net, np.load(p, allow_pickle=False, mmap_mode='r')).tolist()
      if (i + 1) % 5 == 0:
        print(name, i + 1, 'events', flush=True)
    with (results / (name + '.json')).open('w') as f:
      json.dump(votes, f, indent=2, allow_nan=False)
    del net


def signal_tests(path, observed, actors):
  p = xy(path)
  q = xy(observed)
  last = float(np.linalg.norm(p[-1] - p[-2]))
  error = float(np.linalg.norm(p[-1] - q[-1]))
  depart = bool(p[-1, 0] >= 5 and last >= 2)
  progress = bool(p[-1] @ q[-1] >= 0.5 * (q[-1] @ q[-1]) and np.linalg.norm(q[-1]) > 0.1)
  clear = not actors.overlaps(p)
  return {
    'predicted_still': last <= 1.0,
    'stop': last <= 1.0 and error <= 5.0,
    'stop_3m': last <= 1.0 and error <= 3.0,
    'stop_7m': last <= 1.0 and error <= 7.0,
    'depart': depart,
    'clear': clear,
    'progress': progress,
    'clear_and_progress': clear and progress,
    'narrow_clear': not actors.overlaps(p, width=1.6),
    'wide_clear': not actors.overlaps(p, width=2.0),
  }


def check_lead(actors):
  """Confirm a stationary vehicle with enough tracked observations near the forward axis."""
  classes = ['REGULAR_VEHICLE', 'LARGE_VEHICLE', 'SCHOOL_BUS', 'TRUCK', 'TRUCK_CAB', 'BUS', 'BOX_TRUCK', 'ARTICULATED_BUS']
  x, y = actors.center.T
  mask = (actors.t < 1.05) & (np.abs(y) < 2.1) & (x > 3.0) & (x < 65.0) & np.isin(actors.labels, classes)
  candidates = []
  for key in set(actors.ids[mask]):
    z = mask & (actors.ids == key)
    order = np.argsort(actors.t[z])
    t = actors.t[z][order]
    points = actors.center[z][order]
    if len(t) < 7 or t[0] > 0.15 or t[-1] - t[0] < 0.6:
      continue
    v = np.linalg.norm(points[-1] - points[0]) / (t[-1] - t[0])
    candidates.append((float(points[0, 0]), float(v)))
  if not candidates:
    return None
  dist, speed = min(candidates)
  return {'range_m': dist, 'speed_m_s': speed, 'stationary': speed < 1.0}


def evaluate(root, out, entry, receipt, labels, raw=None):
  predictions = {CHAT: verify(root, entry, receipt)}
  for net in MODELS:
    predictions[net] = json.loads((out / (net + '.json')).read_text())
    check(set(predictions[net]) == set(predictions[CHAT]), 'incomplete network predictions')
  roles = json.loads((root / 'selection.json').read_text())
  index = json.loads((root / 'task/sealed/index.json').read_text())
  tags = json.loads(labels.read_text())
  check(set(tags) == set(roles), 'manual labels must cover every case')
  if raw is None:
    raw = root / 'raw'
  signal_set = all(k.startswith('S') for k in roles)
  details = []
  rows = []
  for key, meta in roles.items():
    group = meta['group']
    label = tags[key]
    check(label in ('red', 'green', 'queue', 'other', 'uncertain'), 'unknown visual label')
    folder = (raw / meta['record']).resolve()
    check(folder.is_relative_to(raw.resolve()), 'unexpected dataset path')
    scene = Scene(folder)
    t = scene.seconds(index[key]['stamp'])
    check(scene.has_labels(t) and t > 2 and t + 5 <= scene.t[-1], 'insufficient reference coverage')
    truth = scene.path(t)
    actors = scene.actors(t)
    forecasts = {k: xy(v[key]) for k, v in predictions.items()}
    forecasts[BASELINE] = scene.baseline(t)
    forecasts[STILL] = np.zeros_like(truth)
    lead = check_lead(actors)
    if group == 'stop' and label == 'queue' and lead and lead['stationary']:
      subtype = 'stopped_car'
    elif group == 'stop' and label == 'red':
      subtype = 'red_light'
    elif group == 'depart' and label == 'green':
      subtype = 'green_light'
    elif group == 'move' and label == 'green':
      subtype = 'green_approach'
    else:
      subtype = 'unclassified'
    if group in ('control', 'conflict'):
      check(not actors.overlaps(truth) and actors.overlaps(forecasts[BASELINE]) == (group == 'conflict'), 'event geometry changed')
    rec = {'case': key, 'panel': group, 'source': key, 'subtype': subtype, 'visual': label}
    results = {}
    for name, path in forecasts.items():
      score = {**metrics(path, truth), **signal_tests(path, truth, actors)}
      rows.append({**rec, 'model': name, **score})
      results[name] = score
    details.append(
      {
        **rec,
        'card_sha256': index[key]['card_sha256'],
        'observed': truth.tolist(),
        'forecasts': {name: v.tolist() for name, v in forecasts.items()},
        'diagnostics': results,
        'lead': lead,
        'recorded_overlap': actors.overlaps(truth),
      }
    )
  with (out / 'cases.csv').open('w', newline='') as f:
    w = csv.DictWriter(f, list(rows[0]))
    w.writeheader()
    w.writerows(rows)
  scores = {}
  sections = (
    ('stop', 'move', 'red_light', 'green_approach') if signal_set else ('stop', 'depart', 'conflict', 'control', 'red_light', 'stopped_car', 'green_light')
  )
  for field in sections:
    scores[field] = {}
    for name in [*predictions, BASELINE, STILL]:
      subset = [x for x in rows if field in [x['panel'], x['subtype']] and x['model'] == name]
      scores[field][name] = {'n': len(subset)}
      if subset:
        scores[field][name].update(summarize(subset))
        for k in ('predicted_still', 'stop', 'stop_3m', 'stop_7m', 'depart', 'clear', 'progress', 'clear_and_progress', 'narrow_clear', 'wide_clear'):
          scores[field][name][k] = sum(row[k] for row in subset)
  for filename, values in [('trajectories', details), ('scores', scores)]:
    (out / (filename + '.json')).write_text(json.dumps(values, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument('mode', choices=('seal', 'run', 'score'))
  p.add_argument('root', type=Path)
  p.add_argument('entry', type=Path)
  p.add_argument('receipt', type=Path)
  p.add_argument('--weights', type=Path)
  p.add_argument('--results', type=Path)
  p.add_argument('--labels', type=Path)
  p.add_argument('--raw', type=Path)
  p.add_argument('--threads', default=6, type=int)
  a = p.parse_args()
  if a.mode == 'seal':
    verify(a.root, a.entry, a.receipt, seal=True)
  elif a.mode == 'run':
    if not a.weights or not a.results or not 1 <= a.threads <= 32:
      p.error('need --weights, --results and 1..32 threads')
    run(a.root, a.weights, a.results, a.entry, a.receipt, a.threads)
  else:
    if not a.labels or not a.results:
      p.error('need --labels and --results')
    evaluate(a.root, a.results, a.entry, a.receipt, a.labels, a.raw)
