import csv
import json
import math
import numpy as np
import pytest
from . import compare as c
from . import entrants
from . import packets as p


def test_geometry_and_conventions():
  times = np.arange(501) / 100
  speed = np.ones_like(times) * 10
  ref = c.positions(times, speed, np.zeros_like(times))
  np.testing.assert_allclose(ref, np.c_[10 * c.HORIZONS, np.zeros(5)], atol=1e-10)
  for sign in (-1, 1):
    yaw = np.full_like(times, sign * math.pi / 10)
    path = c.positions(times, speed, yaw)
    radius = 100 / math.pi
    np.testing.assert_allclose(path[-1], [radius, radius * sign], atol=3e-5)
  with pytest.raises(ValueError):
    c.positions(times[::-1], speed, yaw)
  with pytest.raises(ValueError):
    c.positions(times, speed[:-1], yaw)
  with pytest.raises(ValueError):
    c.positions(times, speed, np.full_like(times, np.nan))


def test_control_is_causal():
  ts = np.arange(-5.0, 506.0) / 100.0
  values = np.where(ts <= 0.0, 7.0, 2.0)
  gyro = np.zeros((len(ts), 4))
  gyro[:, 0] = ts
  meta = {'t': [0], 'state': np.column_stack((ts, values)), 'gyro': gyro, 'rpy': np.zeros((1, 3))}
  real, base = c.reference(meta, 0)
  assert base[-1, 0] == pytest.approx(35)
  assert real[-1, 0] == pytest.approx(10.025)
  meta['gyro'] = gyro[:-8]
  with pytest.raises(ValueError, match='extrapolation'):
    c.reference(meta, 0)


def test_metrics_and_cluster_weighting():
  path = np.array([[5.0, 0], [10, 0], [15, 0], [19, 0], [22, 0]])
  m = c.metrics(path + np.array([3.0, 4.0]), path)
  assert (m['ade_m'], m['endpoint_m'], m['forward_mae_m'], m['lateral_mae_m']) == (5, 5, 3, 4)
  assert m['slowing_observed']
  assert not c.metrics(path, path + np.array([[-0.01, 0.0], [0, 0], [0, 0], [0, 0], [0, 0]]))['slowing_observed']
  rows = [
    {'model': n, 'source': source, 'case': k, 'ade_m': d if n == 'a' else 0.0}
    for k, source, d in [('1', 'P', 2.0), ('2', 'P', 2.0), ('3', 'Q', -2.0)]
    for n in ('a', 'b')
  ]
  assert c.paired(rows, 'a', 'b')['mean_ade_delta_m'] == 0.0
  assert c.paired(rows, 'a', 'b')['cluster_bootstrap_95_m'] == [-2.0, 2.0]


def test_cohorts_do_not_share_frames():
  s = np.arange(6001) / 100
  state = np.c_[s, 25.0 - 15.0 * np.clip((s - 37.0) / 5.0, 0, 1)]
  d = {'t': np.arange(1200) / 20.0, 'cal_age': np.zeros(1200), 'state': state, 'gyro': np.c_[s, np.zeros((len(s), 3))]}
  chosen = p.choose(d)
  assert chosen == [160, 540, 740, 920]
  assert np.all(np.diff(chosen) > 140)
  d['cal_age'][160] = -1
  with pytest.raises(ValueError):
    p.choose(d)


def test_reject_invalid_xy():
  for x in [np.zeros((2, 5)), np.full((5, 2), np.nan), np.full((5, 2), np.inf), np.full((5, 2), 1e3), [['1', '2']] * 5]:
    with pytest.raises(ValueError):
      c.xy(x)


def make_task(root):
  task = root / 'task'
  (task / 'cards').mkdir(parents=True)
  ids = ['C01', 'C02']
  for k in ids:
    (task / 'cards' / (k + '.jpg')).write_text(k)
  hashes = {k: p.digest(task / 'cards' / (k + '.jpg')) for k in ids}
  (task / 'card-manifest.json').write_text(json.dumps(hashes))
  (task / 'sealed').mkdir()
  (task / 'sealed/index.json').write_text(json.dumps({k: {'source': 'ROAD', 'anchor': 160} for k in ids}))
  np.savez(task / 'sealed/ROAD.npz', t=np.arange(3.0))
  return task, hashes


def make_entry(root, hashes):
  entry = root / 'choice.jsonl'
  entry.write_text(''.join(json.dumps({'case': k, 'card_sha256': h, 'xy': [[1.0, 0.0]] * 5}) + '\n' for k, h in hashes.items()))
  return entry


def assert_answers_covered(task, entry, receipt):
  index, motion = task / 'sealed/index.json', task / 'sealed/ROAD.npz'
  for path, change in [(index, index.read_bytes().replace(b'160', b'540')), (motion, motion.read_bytes() + b' ')]:
    original = path.read_bytes()
    assert change != original
    path.write_bytes(change)
    with pytest.raises(ValueError, match='changed'):
      c.verify(task, entry, receipt)
    path.write_bytes(original)
  c.verify(task, entry, receipt)


def test_receipt_covers_the_answers(tmp_path):
  task, hashes = make_task(tmp_path)
  entry, receipt = make_entry(tmp_path, hashes), tmp_path / 'receipt.json'
  c.freeze(task, entry, receipt)
  assert_answers_covered(task, entry, receipt)
  with pytest.raises(ValueError, match='already'):
    c.append_answers(task, entry, receipt)


def test_addendum_covers_an_older_receipt(tmp_path):
  task, hashes = make_task(tmp_path)
  entry, receipt = make_entry(tmp_path, hashes), tmp_path / 'receipt.json'
  receipt.write_text(json.dumps(c.build_lock(task, entry)))
  before = receipt.read_bytes()
  c.verify(task, entry, receipt)
  c.append_answers(task, entry, receipt)
  assert receipt.read_bytes() == before
  assert_answers_covered(task, entry, receipt)
  with pytest.raises(FileExistsError):
    c.append_answers(task, entry, receipt)
  receipt.write_bytes(before + b' ')
  with pytest.raises(ValueError, match='another receipt'):
    c.verify(task, entry, receipt)


def test_external_csv_and_seal(tmp_path):
  task, h = make_task(tmp_path)
  pack = tmp_path / 'blind'
  entrants.make_pack(task, pack)
  assert {p.name for p in pack.iterdir()} == {'PROMPT.md', 'template.csv', 'cards', 'card-manifest.json'}
  src = tmp_path / 'entry.csv'
  with src.open('w', newline='') as f:
    w = csv.writer(f)
    w.writerow(entrants.COLUMNS)
    for k in reversed(h):
      w.writerow([k] + list(range(10)))
  entry = tmp_path / 'choice.jsonl'
  receipt = tmp_path / 'sealed.json'
  entrants.convert(src, pack, entry)
  c.freeze(task, entry, receipt)
  before = c.verify(task, entry, receipt)
  assert before['C02'].tolist() == np.arange(10).reshape(5, 2).tolist()
  with pytest.raises(FileExistsError):
    c.freeze(task, entry, receipt)
  rows = entry.read_text().splitlines()
  for bad in [rows[:1], rows + rows[:1], [rows[0].replace('C01', 'C00'), rows[1]], [rows[0].replace(h['C01'], 'bad'), rows[1]]]:
    other = tmp_path / 'corrupt'
    other.write_text('\n'.join(bad))
    with pytest.raises(ValueError):
      c.read_entry(other, h)
  original = entry.read_text()
  entry.write_text(original + ' ')
  with pytest.raises(ValueError):
    c.verify(task, entry, receipt)
  entry.write_text(original)
  (task / 'cards' / 'C02.jpg').write_text('wrong scene')
  with pytest.raises(ValueError):
    c.verify(task, entry, receipt)


def test_no_malformed_packet(tmp_path):
  task, _h = make_task(tmp_path)
  for values in [['bad'], ['nan'] * 10, ['1'] * 9, ['0'] * 10]:
    with (tmp_path / 'invalid.csv').open('w', newline='') as f:
      w = csv.writer(f)
      w.writerow(entrants.COLUMNS)
      w.writerow(['C01', *values])
    with pytest.raises(ValueError):
      entrants.convert(tmp_path / 'invalid.csv', task, tmp_path / 'entry')
  with pytest.raises(ValueError):
    c.validate_manifest({'../b': 'a' * 64})


def test_plan_decoding_and_state_reset():
  from types import SimpleNamespace as Item

  class Fake:
    calls = 0

    def get_inputs(self):
      return [
        Item(name=n, type='tensor(float)', shape=(1, 2)) for n in ['new_img', 'traffic_convention', 'action_t', 'state_img_q', 'state_feat_q', 'state_desire_q']
      ]

    def get_outputs(self):
      return [Item(name=n) for n in ['outputs', 'next_state_img_q', 'next_state_feat_q', 'next_state_desire_q']]

    def run(self, unused, feed):
      assert (feed['state_img_q'] == self.calls % 41).all()
      assert (feed['new_img'] == self.calls % 41).all()
      assert (feed['traffic_convention'] == [1, 0]).all()
      self.calls += 1
      plan = np.zeros((1, 2066))
      plan[0, 917:1412].reshape(33, 15)[:, :2] = np.outer(c.C.T_IDXS, [4.0, -0.2])
      return [plan, feed['state_img_q'] + 1, feed['state_feat_q'] + 1, feed['state_desire_q'] + 1]

  pairs = np.broadcast_to(np.arange(41, dtype=np.uint8).reshape(41, 1, 1, 1, 1), (41, 2, 6, 128, 256))
  mock = Fake()
  for _ in range(2):
    np.testing.assert_allclose(c.forecast(mock, pairs), np.outer(c.HORIZONS, [4.0, -0.2]))
  with pytest.raises(ValueError):
    c.forecast(mock, pairs[:40])
