import json
import numpy as np
import pytest
from .challenge import signal_tests, check_lead, verify
from .events import Actors, intersects, rotate, path_yaw, pick
from .packets import digest


def world(x=10.0, y=0.0, v=0.0, heading=0.0):
  t = np.arange(1, 51) / 10.0
  return Actors(
    t, np.c_[x + v * t, np.full_like(t, y)], np.full_like(t, heading), np.tile([4.5, 1.8], (50, 1)), np.repeat('REGULAR_VEHICLE', 50), np.repeat('one', 50)
  )


def test_actors_overlap_and_progress():
  a = world()
  forward = np.c_[np.arange(1, 6) * 3.0, np.zeros(5)]
  stopped = np.zeros((5, 2))
  assert a.overlaps(forward)
  assert not a.overlaps(stopped)
  assert not world(y=4.5).overlaps(forward)
  assert not world(v=4.0).overlaps(forward)
  assert signal_tests(stopped, forward, a)['clear']
  assert not signal_tests(stopped, forward, a)['clear_and_progress']
  assert signal_tests(forward, forward, world(y=4.5))['clear_and_progress']
  assert signal_tests(forward, forward, a)['depart']
  assert signal_tests(stopped, stopped, a)['stop']
  assert not signal_tests(stopped, forward, a)['stop']
  assert check_lead(a)['stationary']
  assert not check_lead(world(v=1.7))['stationary']
  assert check_lead(world(y=-8.0)) is None
  with pytest.raises(ValueError):
    a.clips(stopped[:4])
  with pytest.raises(ValueError):
    a.clips(stopped * np.nan)


def test_axes_and_rotated_box():
  axes = np.array([[1.0, 0.0], [0.0, 1.0]])
  np.testing.assert_allclose(rotate(axes, np.pi / 2), [[0.0, 1.0], [-1.0, 0.0]], atol=1e-14)
  pos = np.zeros((3, 2))
  other = np.array([[0, 2.0], [1.4, 3.11], [8.0, 0.0]])
  sizes = np.array([[4.5, 1.8]] * 3)
  assert not intersects(pos, np.zeros(3), other, np.zeros(3), sizes).any()
  assert intersects(pos, np.zeros(3), other, np.full(3, np.pi / 2), sizes).tolist() == [True, True, False]
  pth = np.c_[np.zeros(5), [0.0, 0.5, 1.0, 1.0, 1.01]]
  np.testing.assert_allclose(path_yaw(pth), np.r_[0.0, np.repeat(np.pi / 2, 4)])


def test_no_reuse_in_selection():
  c = {str(i): {'stop': 20, 'depart': 32, 'control': 18, 'conflict': 73} for i in range(100)}
  result = pick(c)
  assert len(result) == 64 == len({r['record'] for r in result.values()})
  assert result == pick(dict(reversed(list(c.items()))))


def test_no_object_and_edge_tolerance():
  a = world(y=1.86)
  path = np.c_[np.arange(1.0, 6.0) * 4.0, np.zeros(5)]
  row = signal_tests(path, path, a)
  assert row['clear'] and not row['wide_clear']
  empty = Actors(np.empty(0), np.empty((0, 2)), np.empty(0), np.empty((0, 2)), np.empty(0), np.empty(0))
  assert not empty.overlaps(path)
  assert check_lead(empty) is None


def test_source_time_as_integer():
  from .events import Scene

  scene = Scene.__new__(Scene)
  scene.epoch = 315969904399927214
  assert scene.seconds(scene.epoch + 11) == pytest.approx(11e-9, abs=1e-15)


def test_event_receipt_covers_index_and_selection(tmp_path):
  task = tmp_path / 'task'
  for folder in ('cards', 'sealed'):
    (task / folder).mkdir(parents=True)
  (task / 'cards/E01.jpg').write_text('card')
  (task / 'sealed/E01.npy').write_text('frames')
  card = digest(task / 'cards/E01.jpg')
  index, selection = task / 'sealed/index.json', tmp_path / 'selection.json'
  (task / 'card-manifest.json').write_text(json.dumps({'E01': card}))
  index.write_text(json.dumps({'E01': {'card_sha256': card, 'paired_sha256': digest(task / 'sealed/E01.npy'), 'stamp': 160}}))
  selection.write_text(json.dumps({'E01': {'record': 'val/a/', 'group': 'stop'}}))
  entry, receipt = tmp_path / 'direct.jsonl', tmp_path / 'receipt.json'
  entry.write_text(json.dumps({'case': 'E01', 'card_sha256': card, 'xy': [[1.0, 0.0]] * 5}))
  verify(tmp_path, entry, receipt, seal=True)
  verify(tmp_path, entry, receipt)
  for path, old, new in [(index, '160', '540'), (selection, 'stop', 'move')]:
    original = path.read_text()
    path.write_text(original.replace(old, new))
    with pytest.raises(ValueError, match='invalid receipt'):
      verify(tmp_path, entry, receipt)
    path.write_text(original)
