from __future__ import annotations
from multiprocessing import get_context
import numpy as np
import pytest
from .rig import Alignment, Camera, Projector, View, directions, ground
from .transport import ReplayBus, Receiver, from_nv12, to_nv12


def fixture(role, angle=0.0):
  yaw = np.deg2rad(angle)
  R = np.array([[np.cos(yaw), -np.sin(yaw), 0.0], [np.sin(yaw), np.cos(yaw), 0.0], [0.0, 0.0, 1.0]])
  axes = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
  K = np.array([[23.0, 0.0, 32.0], [0.0, 23.0, 24.0], [0.0, 0.0, 1.0]])
  return Camera(role, 64, 48, K, R @ axes, np.array([0.0, 0.0, 1.3]))


def test_clock_selection_and_missing():
  a = Alignment({View.BUMPER: [100, 200, 300], View.REAR: [99, 310]}, 10)
  assert len(a.at(100)) == 2
  assert a.at(200) == {View.BUMPER: (1, 200)}
  assert a.at(300)[View.REAR] == (1, 310)
  assert a.at(301) == {}
  with pytest.raises(ValueError):
    a.at(301)
  with pytest.raises(ValueError):
    Alignment({View.LEFT: [4, 4]}, 1)
  with pytest.raises(ValueError):
    Alignment({View.REAR: [4, 2]}, 1)
  with pytest.raises(ValueError):
    Alignment({View.REAR: [1]}, -1)


def test_projection_orientation():
  v = fixture(View.BUMPER)
  x, y, ok = v.project(np.array([[7, 0, 1.3], [7, 2, 1.3], [-1, 0, 1.3], [7, 0, 0.0]]))
  assert x[0] == 32 and y[0] == 24 and x[1] < 32 and y[3] > 24
  assert list(ok) == [True, True, False, True]
  r = fixture(View.REAR, 180)
  assert r.project(np.array([[-4, 0, 1.3]]))[2].all()
  assert not r.project(np.array([[4, 0, 1.3]]))[2].any()


def test_lenses():
  from dataclasses import replace

  cam = fixture(View.BUMPER)
  for mode, coeffs in [('fisheye', (0.0,) * 4), ('brown', (0.0,) * 5)]:
    x, y, ok = replace(cam, lens=mode, coeffs=coeffs).project(np.array([[2, 0, 1.3], [2, 1, 1.3]]))
    assert ok.all() and x[0] == 32 and y[0] == 24 and x[1] < x[0]
  with pytest.raises(ValueError):
    replace(cam, lens='fisheye', coeffs=(0.0,) * 3)
  with pytest.raises(ValueError):
    replace(cam, vehicle_from_camera=np.eye(3) * -1)
  with pytest.raises(ValueError):
    replace(cam, height=37)
  with pytest.raises(ValueError):
    replace(cam, K=np.zeros((3, 3)))


def test_unseen_sector_is_masked():
  cameras = {v: fixture(v, yaw) for v, yaw in [(View.BUMPER, 0), (View.REAR, 180), (View.RIGHT, -90), (View.LEFT, 90)]}
  frames = {v: np.full((48, 64, 3), int(v) * 7, dtype=np.uint8) for v in cameras}
  p = Projector(cameras, directions(720, 48), parallel=True)
  _, mask = p.render(frames)
  assert mask[24].all()
  del frames[View.REAR]
  _, mask = p.render(frames)
  assert mask[24, 360] and not mask[24, 0] and not mask[24, -1]
  _, mask = p.render({})
  assert not mask.any()
  q = Projector(cameras, ground(128, 0.05))
  _, mask = q.render(frames)
  assert not mask[64, 64]


def child(name, cameras, pipe):
  client = Receiver(name, cameras)
  pipe.send('ready')
  while True:
    task = pipe.recv()
    if task is None:
      break
    role, idx, stamp, checksum = task
    buf = client.receive(role, idx, stamp, checksum)
    pipe.send((role, idx, stamp, buf))


def test_rear_bumper_native_processes():
  pytest.importorskip('msgq.visionipc')
  ctx = get_context('spawn')
  cameras = {v: fixture(v) for v in View}
  bus = ReplayBus(cameras)
  local, other = ctx.Pipe()
  worker = ctx.Process(target=child, args=(bus.name, cameras, other))
  worker.start()
  try:
    assert local.poll(15) and local.recv() == 'ready'
    for j in range(6):
      for role in cameras:
        frame = np.full((48, 64, 3), [int(role) * 6, j * 30, 128], np.uint8)
        data = to_nv12(frame)
        stamp = 1_000_000_000 + j * 50_000_000 + int(role) * 100
        crc = bus.publish(role, j, stamp, data)
        local.send((role, j, stamp, crc))
        assert local.poll(4)
        assert local.recv() == (role, j, stamp, data)
        assert np.max(np.abs(from_nv12(data, 64, 48).astype(int) - frame)) < 4
    with pytest.raises(ValueError):
      bus.publish(View.REAR, 2, stamp, data)
    with pytest.raises(ValueError):
      bus.publish(View.REAR, 7, stamp + 1, b'broken')
    with pytest.raises(ValueError):
      bus.publish(0, 10, stamp + 3, data)
    local.send(None)
    worker.join(5)
    assert worker.exitcode == 0
  finally:
    if worker.is_alive():
      worker.terminate()
      worker.join()
    local.close()
    other.close()


def test_local_ingress_and_camera_unplug():
  pytest.importorskip('msgq.visionipc')
  from .inputs import Format, assignment, relay

  class FakeCamera:
    def __init__(self, index):
      self.index = index
      self.count = 0
      self.released = False

    def isOpened(self):
      return True

    def read(self):
      self.count += 1
      if self.count > 3:
        return False, None
      return True, np.full((48, 64, 3), self.index, np.uint8)

    def release(self):
      self.released = True

  devices = {k: FakeCamera(k) for k in [1, 2]}
  m = assignment(['REAR=1', 'BUMPER=2'])
  r = relay(m, {v: Format(v, 64, 48) for v in m}, 1.0, opener=devices.get, announce=lambda x: None)
  assert all(d.released for d in devices.values())
  for role in ('REAR', 'BUMPER'):
    assert r[role]['accepted'] == 3 and r[role]['error'] == 'stream ended'
  for specs in ([], ['SIDE=0'], ['REAR=-1'], ['REAR=0', 'LEFT=0'], ['REAR=1', 'REAR=2'], ['FRONT=https://invalid']):
    with pytest.raises(ValueError):
      assignment(specs)


def test_invalid_input_cannot_be_reused():
  pytest.importorskip('msgq.visionipc')
  import zlib

  cams = {View.REAR: fixture(View.REAR, 180)}
  bus = ReplayBus(cams)
  receiver = Receiver(bus.name, cams)
  payload = bytes(64 * 48 * 3 // 2)
  bus.server.send(int(View.REAR), payload, frame_id=0, timestamp_sof=2, timestamp_eof=2, valid=False)
  with pytest.raises(ValueError, match='valid'):
    receiver.receive(View.REAR, 0, 2, zlib.crc32(payload))
  crc = bus.publish(View.REAR, 1, 3, payload)
  assert receiver.receive(View.REAR, 1, 3, crc) == payload


def test_coverage_runs_and_loss():
  from .coverage import coverage, runs

  assert runs([True, True, False, True, False, True]) == [[0, 2], [3, 4], [5, 6]]
  c = {v: fixture(v, yaw) for v, yaw in [(View.BUMPER, 0), (View.REAR, 180), (View.RIGHT, -90), (View.LEFT, 90)]}
  observed = coverage(c, 720, 128, 0.05)
  assert observed['visible_deg'] == 360.0
  assert 0.0 < observed['ground_fraction'] < 1.0
  rear = observed['cameras']['REAR']
  assert len(rear['unique']) == 2
  assert abs(rear['bearing_deg'] - 180) < 0.01
  assert 250.0 < rear['remaining_deg'] < 320.0
  assert rear['lost_ground_m2'] > 0
