"""Isolated NV12 VisionIPC channels for replay. Leaves camerad and modeld untouched."""

import secrets
import time
import zlib
import numpy as np
from .rig import View, require


def to_nv12(bgr):
  import cv2

  h, w, c = bgr.shape
  require(c == 3 and h % 2 == w % 2 == 0 and bgr.dtype == np.uint8, 'expected an even-sized color frame')
  yuv = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420).reshape(-1)
  ysize = w * h
  data = yuv.copy()
  data[ysize::2] = yuv[ysize : ysize + ysize // 4]
  data[ysize + 1 :: 2] = yuv[ysize + ysize // 4 :]
  return data.tobytes()


def from_nv12(buf, width, height):
  import cv2

  img = np.frombuffer(buf, np.uint8).reshape(height * 3 // 2, width)
  return cv2.cvtColor(img, cv2.COLOR_YUV2BGR_NV12)


class ReplayBus:
  """Clock-preserving local transport, intentionally separate from production endpoints."""

  def __init__(self, cameras):
    from msgq.visionipc import VisionIpcServer

    self.name = 'lab' + secrets.token_hex(4)
    self.server = VisionIpcServer(self.name)
    self.cameras = cameras
    self.last = {}
    for role, c in cameras.items():
      require(isinstance(role, View) and role == c.view and 16 <= int(role) <= 24, 'unexpected stream role')
      self.server.create_buffers(int(role), 3, c.width, c.height)
    self.server.start_listener()

  def publish(self, role, frame_id, ns, bytes_nv12):
    require(role in self.cameras and isinstance(role, View), 'unknown view')
    require(type(ns) is int and ns >= 0 and type(frame_id) is int and 0 <= frame_id < 2**32, 'invalid frame metadata')
    c = self.cameras[role]
    require(len(bytes_nv12) == c.width * c.height * 3 // 2, 'malformed NV12 payload')
    if role in self.last:
      old_id, old_ns = self.last[role]
      require(frame_id > old_id and ns > old_ns, 'duplicate or regressed frame')
    # Source supplies a single capture timestamp. Do not invent exposure duration.
    self.server.send(int(role), bytes_nv12, frame_id=frame_id, timestamp_sof=ns, timestamp_eof=ns, valid=True)
    self.last[role] = (frame_id, ns)
    return zlib.crc32(bytes_nv12)


class Receiver:
  def __init__(self, name, cameras):
    from msgq.visionipc import VisionIpcClient

    require(name.startswith('lab') and name.isalnum() and len(name) <= 24, 'only accepts lab services')
    self.clients = {}
    self.cameras = cameras
    timeout = time.monotonic() + 5
    for role, c in cameras.items():
      client = VisionIpcClient(name, int(role), False)
      while not client.connect(False):
        if time.monotonic() > timeout:
          raise TimeoutError('could not attach to replay service')
        time.sleep(0.01)
      require((client.width, client.height, client.stride, client.uv_offset) == (c.width, c.height, c.width, c.width * c.height), 'format mismatch')
      self.clients[role] = client

  def receive(self, role, frame_id, ns, checksum):
    client = self.clients[role]
    buf = client.recv(1500)
    require(buf is not None, 'frame timeout')
    require(client.valid, 'producer did not mark this lab frame valid')
    require(client.frame_id == frame_id == buf.frame_id and client.timestamp_sof == ns == client.timestamp_eof, 'metadata mismatch')
    payload = bytes(buf.data)
    require(zlib.crc32(payload) == checksum, 'corrupt or overwritten frame')
    return payload
