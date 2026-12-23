"""Bench preview tests using synthetic/recorded NV12 buffers and headless displays."""

from dataclasses import replace
import threading
import time

import numpy as np
import pytest

from .inputs import Format, assignment, relay
from .preview import Preview, Window, lift
from .rig import View
from .test_lens import lens_camera
from .test_surround import fixture
from .transport import to_nv12


def _frame(color):
  return to_nv12(np.full((48, 64, 3), color, dtype=np.uint8))


def test_window_alignment_expiry_and_ordering():
  w = Window([View.FRONT, View.REAR, View.BUMPER], tolerance_ms=25, expire_ms=125)
  f0, r0, b0 = _frame((20, 80, 120)), _frame((90, 40, 20)), _frame((10, 140, 40))

  # Within 25 ms tolerance -> all three included; late-arriving old frame excluded.
  w.accept(View.FRONT, 100_000_000, f0)
  w.accept(View.REAR, 118_000_000, r0)
  w.accept(View.BUMPER, 120_000_000, b0)
  batch = w.take(125_000_000)
  assert set(batch) == {View.FRONT, View.REAR, View.BUMPER}
  assert w.take(126_000_000) == {}

  # Staggered beyond tolerance -> only newest coherent subset is kept.
  w.accept(View.REAR, 200_000_000, r0)
  w.accept(View.BUMPER, 240_000_000, b0)
  batch = w.take(245_000_000)
  assert list(batch) == [View.BUMPER]

  # Expired frames are dropped silently.
  w.accept(View.FRONT, 300_000_000, f0)
  assert w.take(500_000_000) == {}

  # Reject unknown roles, duplicate/regressed stamps, non-int stamps, and future host time.
  with pytest.raises(ValueError):
    w.accept(View.LEFT, 600_000_000, f0)
  with pytest.raises(ValueError):
    w.accept(View.FRONT, 300_000_000, f0)
  with pytest.raises(ValueError):
    w.accept(View.FRONT, 600_000_000.0, f0)
  w.accept(View.FRONT, 600_000_000, f0)
  with pytest.raises(ValueError, match='future'):
    w.take(599_000_000)
  with pytest.raises(ValueError):
    Window([], tolerance_ms=25, expire_ms=125)
  with pytest.raises(ValueError):
    Window([View.REAR], tolerance_ms=125, expire_ms=125)


def test_preview_renders_missing_and_clears_stale_frames():
  shown = []

  def display(img):
    shown.append(img)
    return True

  cameras = {v: fixture(v, yaw) for v, yaw in [(View.BUMPER, 0), (View.RIGHT, -90), (View.REAR, 180), (View.LEFT, 90)]}
  p = Preview(cameras, display=display)

  # Waits one alignment window for remaining cameras before painting first partial set.
  p.offer(View.REAR, 1_000_000_000, _frame((0, 120, 200)))
  assert p.tick(1_010_000_000) is True
  assert shown == []

  # Missing other feeds: renders once alignment window elapses.
  assert p.tick(1_030_000_000) is True
  assert len(shown) == 1 and shown[0] is not None
  partial = shown[0]
  assert partial.shape == (640, 1280, 3) and partial.dtype == np.uint8
  assert p.shown_at == 1_000_000_000

  # Once expired (>125 ms after oldest displayed frame), clears stale frame to NO FRESH DATA.
  assert p.tick(1_130_000_000) is True
  assert len(shown) == 2 and shown[1] is not None
  cleared = shown[1]
  assert p.shown_at is None
  assert not np.array_equal(partial, cleared)
  assert np.array_equal(cleared, p.render({}))

  # Future host timestamp raises instead of stalling in the initial wait gate.
  p.offer(View.BUMPER, 2_000_000_000, _frame((20, 180, 80)))
  p.next_paint = 0
  with pytest.raises(ValueError, match='future'):
    p.tick(1_999_000_000)
  p.close()


def test_preview_all_nine_roles_fit_canvas():
  cameras = {v: fixture(v, i * 40.0) for i, v in enumerate(View)}
  p = Preview(cameras, display=lambda img: True)
  batch = {v: (1_000_000_000, _frame((int(v) * 9, 90, 160))) for v in View}
  img = p.render(batch)
  assert img.shape == (640, 1280, 3) and img.dtype == np.uint8
  assert np.any(img[47:183] != np.array([22, 17, 12], dtype=np.uint8))
  p.close()


def test_relay_with_preview_and_quit_signal():
  pytest.importorskip('msgq.visionipc')

  class FakeCamera:
    def __init__(self, idx):
      self.idx = idx
      self.count = 0
      self.released = False

    def isOpened(self):
      return True

    def read(self):
      self.count += 1
      if self.count > 2:
        return False, None
      return True, np.full((48, 64, 3), 40 + self.idx * 50, dtype=np.uint8)

    def release(self):
      self.released = True

  rendered = []
  cams = {View.REAR: fixture(View.REAR, 180), View.BUMPER: fixture(View.BUMPER, 0)}
  devices = {0: FakeCamera(0), 1: FakeCamera(1)}
  mapping = assignment(['REAR=0', 'BUMPER=1'])
  formats = {v: Format(v, 64, 48) for v in mapping}

  # Mismatched format rejected cleanly before opening devices.
  bad_preview = Preview({View.REAR: fixture(View.REAR, 180)}, display=lambda img: True)
  with pytest.raises(ValueError, match='calibration'):
    relay(mapping, formats, 1.0, opener=devices.get, preview=bad_preview, announce=lambda x: None)

  # Normal relay with preview stops cleanly when display returns False.
  def display(img):
    if img is not None:
      rendered.append(img)
      return False
    return True

  preview = Preview(cams, display=display)
  stats = relay(mapping, formats, 1.0, opener=devices.get, preview=preview, announce=lambda x: None)
  assert all(d.released for d in devices.values())
  assert len(rendered) == 1
  assert any(stats[k]['accepted'] >= 1 for k in stats)


def test_inputs_cli_requires_rig_for_preview():
  import subprocess
  import sys

  proc = subprocess.run(
    [sys.executable, '-m', 'openpilot.tools.surround_lab.inputs', '--device', 'REAR=0', '--width', '64', '--height', '48', '--preview'],
    capture_output=True,
    text=True,
  )
  assert proc.returncode == 2
  assert '--preview requires --rig' in proc.stderr

  proc2 = subprocess.run(
    [sys.executable, '-m', 'openpilot.tools.surround_lab.inputs', '--device', 'REAR=0', '--width', '64', '--height', '48', '--detector', 'yolox.onnx'],
    capture_output=True,
    text=True,
  )
  assert proc2.returncode == 2
  assert '--detector requires --preview' in proc2.stderr


def car_box(cam, x, y):
  """Image box of a car whose near side touches the ground at (x, y)."""
  (u, _), (bottom, top), ok = cam.project(np.array([[x, y, 0.0], [x, y, 1.6]]))
  assert ok.all()
  return [float(u - 4), float(top), float(u + 4), float(bottom)]


def settle(preview, stamp):
  deadline = time.monotonic() + 5
  while preview.observation is None or preview.observation.stamp != stamp:
    assert preview.failure is None and time.monotonic() < deadline
    time.sleep(0.001)


def test_preview_live_bev_tracker_and_sidecar_hud():
  cams = {View.FRONT: fixture(View.FRONT, 0), View.LEFT: fixture(View.LEFT, 90)}
  front, left = car_box(cams[View.FRONT], 8.0, 0.0), car_box(cams[View.LEFT], -2.0, 3.2)

  def fake_detector(bgr):
    # The blue level set in _frame() identifies the camera. 200 is an empty scene.
    blue = int(bgr[0, 0, 0])
    return [] if blue > 150 else [{'label': 'car', 'confidence': 0.9, 'box': front if blue < 40 else left}]

  p_plain = Preview(cams, display=lambda img: True)
  p_bev = Preview(cams, display=lambda img: True, detector=fake_detector, bev_min_hits=2)

  def batch(ms, a=10, b=80):
    return {View.FRONT: (ms * 1_000_000, _frame((a, 50, 50))), View.LEFT: (ms * 1_000_000, _frame((b, 50, 50)))}

  # A pass is drawn with the next frames after it ends.
  p_bev.render(batch(1000))
  assert p_bev.last_tracks == []
  settle(p_bev, 1_000_000_000)
  p_bev.render(batch(1100))
  assert len(p_bev.last_tracks) == 2 and not any(t.confirmed for t in p_bev.last_tracks)
  settle(p_bev, 1_100_000_000)
  b3 = batch(1200)
  img_bev = p_bev.render(b3)
  img_plain = p_plain.render(b3)

  confirmed = [t for t in p_bev.last_tracks if t.confirmed]
  assert len(confirmed) == 2
  alert_kinds = {a['kind'] for a in p_bev.last_alerts}
  assert 'front_conflict' in alert_kinds and 'blind_spot_left' in alert_kinds
  # Bird's-eye panel differs because live BEV tracks + HUD banner are rendered onto it.
  assert not np.array_equal(img_bev[214:616, 868:1270], img_plain[214:616, 868:1270])

  # An outage hides the result at once, and no old track or alert returns with the next frames.
  settle(p_bev, 1_200_000_000)
  p_bev.render({})
  assert p_bev.last_tracks == [] and p_bev.last_alerts == []
  p_bev.render(batch(601_000, 200, 200))
  assert p_bev.last_tracks == [] and p_bev.last_alerts == []
  settle(p_bev, 601_000_000_000)
  p_bev.render(batch(601_100, 200, 200))
  assert p_bev.last_tracks == [] and p_bev.last_alerts == []

  # Neither does a long gap in otherwise continuous painting.
  for ms in (602_000, 602_100):
    p_bev.render(batch(ms))
    settle(p_bev, ms * 1_000_000)
  p_bev.render(batch(605_000, 200, 200))
  assert p_bev.last_tracks == []
  settle(p_bev, 605_000_000_000)
  assert p_bev.observation.tracks == []
  p_plain.close()
  p_bev.close()
  assert not p_bev.worker.is_alive()


def test_slow_detector_never_blanks_the_picture():
  cams = {View.FRONT: fixture(View.FRONT, 0), View.LEFT: fixture(View.LEFT, 90), View.RIGHT: fixture(View.RIGHT, -90)}
  box = car_box(cams[View.FRONT], 8.0, 0.0)
  now = [1_000_000_000]

  def slow_detector(bgr):
    until = now[0] + 60_000_000
    if threading.current_thread() is threading.main_thread():
      now[0] = until
    while now[0] < until:
      time.sleep(0.0002)
    return [{'label': 'car', 'confidence': 0.9, 'box': box}] if int(bgr[0, 0, 0]) < 40 else []

  p = Preview(cams, display=lambda img: True, detector=slow_detector, clock=lambda: now[0])
  sizes, tracked = [], []
  paint = p.render

  def render(batch):
    img = paint(batch)
    sizes.append(len(batch))
    tracked.append(sum(t.confirmed for t in p.last_tracks))
    return img

  p.render = render
  for _ in range(120):
    now[0] += 30_000_000
    for role in cams:
      p.offer(role, now[0], _frame((10 if role == View.FRONT else 80, 50, 50)))
    assert p.tick(now[0])
    time.sleep(0.002)
  assert len(sizes) > 10 and set(sizes) == {3}
  assert max(tracked) == 1
  now[0] += 10_000_000_000
  p.close()


def test_detector_failure_reaches_the_caller():
  def broken(bgr):
    raise ValueError('bad model output')

  p = Preview({View.FRONT: fixture(View.FRONT)}, display=lambda img: True, detector=broken)
  p.render({View.FRONT: (1_000_000_000, _frame((10, 50, 50)))})
  p.worker.join(5)
  with pytest.raises(RuntimeError, match='detection stopped'):
    p.render({View.FRONT: (1_100_000_000, _frame((10, 50, 50)))})
  p.close()


def test_wide_lens_boxes_keep_their_range():
  # The same car seen through a pinhole and through a fisheye must give the same place.
  for angle in (0.0, 40.0, 65.0, 75.0):
    x, y = 5.0 * np.cos(np.radians(angle)), 5.0 * np.sin(np.radians(angle))
    wide = lens_camera('fisheye', (0.05, -0.01, 0.0, 0.0), 380.0)
    facing = lens_camera('pinhole', (), 380.0, yaw=angle)
    found = []
    for cam in (wide, facing):
      (u, _), (bottom, top), ok = cam.project(np.array([[x, y, 0.0], [x, y, 1.1]]))
      assert ok.all()
      box = [float(u - 20), float(top), float(u + 20), float(bottom)]
      found += lift({View.FRONT: cam}, {View.FRONT: {'detections': [{'label': 'car', 'confidence': 0.9, 'box': box}]}}, min_score=0.3)
    assert len(found) == 2
    np.testing.assert_allclose(found[0].point, found[1].point, atol=0.35)


def test_late_frames_replace_an_expired_picture():
  # At 15 fps with 45 ms of delay, the picture on screen expires before the next paint is due.
  cam = fixture(View.FRONT, 0)
  box = car_box(cam, 8.0, 0.0)
  p = Preview({View.FRONT: cam}, display=lambda img: True, detector=lambda im: [{'label': 'car', 'confidence': 0.9, 'box': box}])
  sizes, paint = [], p.render

  def render(batch):
    sizes.append(len(batch))
    img = paint(batch)
    if batch:
      settle(p, batch[View.FRONT][0])
    return img

  p.render = render
  for ms in range(1000, 3000, 5):
    if ms % 65 == 0:
      p.offer(View.FRONT, (ms - 45) * 1_000_000, _frame((10, 50, 50)))
    assert p.tick(ms * 1_000_000)
  assert len(sizes) > 15 and set(sizes) == {1}
  assert any(t.confirmed for t in p.last_tracks)
  assert p.tick(4_000_000_000) and sizes[-1] == 0
  p.close()


def test_car_cut_off_at_the_bottom_edge_is_kept():
  wide = replace(lens_camera('fisheye', (0.05, -0.01, 0.0, 0.0), 380.0, yaw=90), view=View.LEFT)
  for cam in (fixture(View.LEFT, 90), wide):
    box = [cam.width * 0.3, cam.height * 0.3, cam.width * 0.7, float(cam.height)]
    (found,) = lift({View.LEFT: cam}, {View.LEFT: {'detections': [{'label': 'car', 'confidence': 0.9, 'box': box}]}}, min_score=0.3)
    assert abs(found.x) < 1.0 and 1.0 < found.y < 6.0


def test_detector_failure_in_the_last_pass_is_reported(monkeypatch, tmp_path):
  from . import detector, inputs

  def broken(bgr):
    raise ValueError('bad model output')

  def one_frame(mapping, formats, seconds, *, preview, announce):
    preview.render({View.FRONT: (1_000_000_000, _frame((10, 50, 50)))})
    return {'FRONT': {'error': None, 'accepted': 1}}

  monkeypatch.setattr(detector, 'Detector', lambda *_: broken)
  monkeypatch.setattr(inputs, 'relay', one_frame)
  monkeypatch.setattr(inputs, 'load_rig', lambda _: {View.FRONT: fixture(View.FRONT)})
  monkeypatch.setattr(Preview, '_screen', lambda self, img: True)
  for name in ('namedWindow', 'resizeWindow', 'destroyWindow'):
    monkeypatch.setattr(f'cv2.{name}', lambda *_: None)
  monkeypatch.setattr('cv2.currentUIFramework', lambda: 'test', raising=False)
  monkeypatch.setattr('sys.argv', ['inputs', '--device', 'FRONT=0', '--width', '64', '--height', '48', '--rig', 'r', '--preview', '--detector', 'd'])
  with pytest.raises(RuntimeError, match='detection stopped'):
    inputs.main()
