"""Bench preview tests using synthetic/recorded NV12 buffers and headless displays."""

import numpy as np
import pytest

from .inputs import Format, assignment, relay
from .preview import Preview, Window
from .rig import View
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


def test_preview_live_bev_tracker_and_sidecar_hud():
  cams = {View.FRONT: fixture(View.FRONT, 0), View.LEFT: fixture(View.LEFT, 90)}
  # Project a ground point in the left blind spot (-2 m behind, +3.2 m left) into LEFT camera pixels.
  pt_bs = np.array([[-2.0, 3.2, 0.0]])
  (u_bs,), (v_bs,), ok_bs = cams[View.LEFT].project(pt_bs)
  assert ok_bs[0]
  # And a vehicle 8 m ahead into FRONT camera pixels.
  pt_fr = np.array([[8.0, 0.0, 0.0]])
  (u_fr,), (v_fr,), ok_fr = cams[View.FRONT].project(pt_fr)
  assert ok_fr[0]

  def fake_detector(bgr):
    # Distinguish cameras via constant BGR color tag used in _frame().
    if int(bgr[0, 0, 0]) == 10:
      return [{'label': 'car', 'confidence': 0.9, 'box': [float(u_fr - 6), float(v_fr - 10), float(u_fr + 6), float(v_fr)]}]
    return [{'label': 'car', 'confidence': 0.85, 'box': [float(u_bs - 6), float(v_bs - 10), float(u_bs + 6), float(v_bs)]}]

  p_plain = Preview(cams, display=lambda img: True)
  p_bev = Preview(cams, display=lambda img: True, detector=fake_detector, bev_min_hits=2)

  b1 = {View.FRONT: (1_000_000_000, _frame((10, 50, 50))), View.LEFT: (1_000_000_000, _frame((80, 50, 50)))}
  b2 = {View.FRONT: (1_100_000_000, _frame((10, 50, 50))), View.LEFT: (1_100_000_000, _frame((80, 50, 50)))}
  p_bev.render(b1)
  assert len([t for t in p_bev.last_tracks if t.confirmed]) == 0
  img_bev = p_bev.render(b2)
  img_plain = p_plain.render(b2)

  confirmed = [t for t in p_bev.last_tracks if t.confirmed]
  assert len(confirmed) == 2
  alert_kinds = {a['kind'] for a in p_bev.last_alerts}
  assert 'front_conflict' in alert_kinds and 'blind_spot_left' in alert_kinds
  # Bird's-eye panel differs because live BEV tracks + HUD banner are rendered onto it.
  assert not np.array_equal(img_bev[214:616, 868:1270], img_plain[214:616, 868:1270])

  # Empty batch resets live BEV state cleanly.
  p_bev.render({})
  assert p_bev.last_tracks == [] and p_bev.last_alerts == []
  p_plain.close()
  p_bev.close()
