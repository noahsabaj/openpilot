"""Seven-camera RGB perception in a local replay. Inputs are limited to camera images and ego odometry."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import cv2
import numpy as np

from .bev import evaluate_sidecar
from .depth import MotionFilter, fuse, lift
from .detector import Detector, decode
from .rig import View, require

RING = (View.FRONT_LEFT, View.FRONT, View.FRONT_RIGHT, View.LEFT, View.RIGHT, View.REAR_LEFT, View.REAR_RIGHT)
FORWARD = RING[:3]


@dataclass(frozen=True)
class Tile:
  role: View
  source: tuple[int, int, int, int]
  tile: tuple[int, int, int, int]
  crop: bool

  def restore(self, det):
    x, y, w, h = self.tile
    a, b, c, d = self.source
    x1, y1, x2, y2 = det['box']
    if not (x <= (x1 + x2) * 0.5 < x + w and y <= (y1 + y2) * 0.5 < y + h):
      return None
    if self.crop and (x1 <= x + 1 or y1 <= y + 1 or x2 >= x + w - 1 or y2 >= y + h - 1):
      return None
    if min(x2, x + w) - max(x1, x) < 0.82 * (x2 - x1) or min(y2, y + h) - max(y1, y) < 0.82 * (y2 - y1):
      return None
    box = [a + max(0.0, x1 - x) * c / w, b + max(0.0, y1 - y) * d / h, a + min(w, x2 - x) * c / w, b + min(h, y2 - y) * d / h]
    if box[2] - box[0] < 1 or box[3] - box[1] < 2:
      return None
    return dict(det, box=box)


def pack_views(rgb, roles):
  """Single 640-square YOLOX input, including a high-resolution center crop.

  Each detection is mapped back to its own camera's original calibration. The
  model is never asked to locate objects on the seams of a stitched panorama.
  """
  require(set(rgb) == set(RING), 'seven synchronized views required')
  canvas = np.full((640, 640, 3), 114, np.uint8)
  tiles = []

  def tile(role, extent, dest, zoom):
    if role not in roles:
      return
    x, y, w, h = dest
    a, b, c, d = extent
    image = rgb[role][b : b + d, a : a + c]
    canvas[y : y + h, x : x + w] = cv2.resize(image[..., ::-1], (w, h), interpolation=cv2.INTER_LINEAR)
    tiles.append(Tile(role, extent, dest, zoom))

  for k, role in enumerate(RING):
    arr = rgb[role]
    require(arr.dtype == np.uint8 and arr.ndim == 3 and arr.shape[2] == 3, 'RGB uint8 expected')
    h, w = arr.shape[:2]
    tile(role, (0, 0, w, h), (4 + 212 * (k % 3), 318 + 107 * (k // 3), 208, 104), False)
  h, w = rgb[View.FRONT].shape[:2]
  tile(View.FRONT, (round(w * 0.29), round(h * 0.34), round(w * 0.42), round(h * 0.402)), (0, 0, 640, 308), True)
  for j, role in enumerate((View.FRONT_LEFT, View.FRONT_RIGHT)):
    h, w = rgb[role].shape[:2]
    tile(role, (round(w * (0.49 if not j else 0)), round(h * 0.25), w // 2, h // 2), (216 + j * 212, 532, 208, 104), True)
  return canvas, tiles


def unpack_views(tiles, detections, ns):
  out = {role.name: {'ns': ns, 'detections': []} for role in RING}
  for det in sorted(detections, key=lambda item: -item['confidence']):
    for tile in tiles:
      decoded = tile.restore(det)
      if decoded is None:
        continue
      accepted = out[tile.role.name]['detections']
      x1, y1, x2, y2 = decoded['box']
      # Same camera may have full-frame and zoom boxes. Never double-count a vote.
      duplicate = False
      for prior in accepted:
        if prior['label'] != det['label']:
          continue
        a, b, c, d = prior['box']
        overlap = max(0.0, min(x2, c) - max(x1, a)) * max(0.0, min(y2, d) - max(y1, b))
        if overlap > 0.58 * min((x2 - x1) * (y2 - y1), (c - a) * (d - b)):
          duplicate = True
          break
      if not duplicate:
        accepted.append(decoded)
      break
  return out


class ImageTracks:
  def __init__(self, detector: Detector, *, roles=RING, threshold=0.28, ground_z=0.0, ego_box=(-2.4, 2.6, -1.22, 1.22)):
    require(set(roles).issubset(RING) and View.FRONT in roles and 0.1 <= threshold < 1.0, 'invalid layout')
    self.detector = detector
    self.roles = roles
    self.threshold = threshold
    self.ground_z = ground_z
    self.ego_box = ego_box

  def reset(self, cameras):
    require(set(cameras) == set(RING), 'missing calibration')
    self.cameras = dict(cameras)
    self.tracker = MotionFilter()
    self.frames = 0
    self.times = []
    self.packets = {}
    self.measurements = []
    self.detections = {role.name: 0 for role in RING}

  def detect(self, ns, rgb):
    for role in RING:
      cam = self.cameras[role]
      require(role in rgb and rgb[role].shape[:2] == (cam.height, cam.width), 'calibration does not match image')
    pic, tiles = pack_views(rgb, self.roles)
    raw = self.detector.model.run(['output'], {'images': np.ascontiguousarray(pic.transpose(2, 0, 1)[None], dtype=np.float32)})[0]
    detections = decode(raw, 1.0, 640, 640, self.threshold)
    self.packets = unpack_views(tiles, detections, ns)
    for view, pkt in self.packets.items():
      self.detections[view] += len(pkt['detections'])
    self.frames += 1
    self.measurements = fuse(
      lift(self.cameras, self.packets, min_score=self.threshold, ground_z=self.ground_z, ego_box=self.ego_box)
    )
    return self.measurements

  def step(self, ns, pos, heading, speed, rgb):
    tic = time.perf_counter()
    c, s = math.cos(heading), math.sin(heading)
    pose = (np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]), np.array([pos[0], pos[1], 0.0]))
    objects = None if rgb is None else self.detect(ns, rgb)
    tracks = self.tracker.step(ns, objects, pose)
    alerts = evaluate_sidecar(tracks, ego_vx_mps=speed)
    if rgb is not None:
      self.times.append(1000 * (time.perf_counter() - tic))
    return tracks, alerts
