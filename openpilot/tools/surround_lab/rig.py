"""Passive surround-camera calibration and alignment. No controller dependencies.

Vehicle axes are x forward, y left, z up. Image axes are x right, y down, z forward.
Azimuth is clockwise, zero forward. Timestamp units are nanoseconds.
"""

from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from bisect import bisect_left
import json
import numpy as np
import itertools


class View(IntEnum):
  # Private stream namespace on a separate local VisionIPC server.
  FRONT = 16
  FRONT_RIGHT = 17
  RIGHT = 18
  REAR_RIGHT = 19
  REAR = 20
  REAR_LEFT = 21
  LEFT = 22
  FRONT_LEFT = 23
  BUMPER = 24


def require(condition, reason):
  if not condition:
    raise ValueError(reason)


@dataclass(frozen=True)
class Camera:
  view: View
  width: int
  height: int
  K: np.ndarray
  vehicle_from_camera: np.ndarray
  center: np.ndarray
  lens: str = 'pinhole'
  coeffs: tuple = ()

  def __post_init__(self):
    require(isinstance(self.view, View), 'unknown camera role')
    require(self.width > 0 and self.height > 0 and self.width % 2 == 0 and self.height % 2 == 0, 'expected even NV12 dimensions')
    K, R, C = self.K, self.vehicle_from_camera, self.center
    require(K.shape == (3, 3) and R.shape == (3, 3) and C.shape == (3,), 'camera matrix shapes')
    require(all(np.isfinite(t).all() for t in [K, R, C, self.coeffs]), 'non-finite calibration')
    require(K[0, 0] > 0 and K[1, 1] > 0 and np.allclose(K[2], [0, 0, 1]), 'invalid intrinsics')
    require(abs(np.linalg.det(R) - 1) < 1e-4 and np.allclose(R.T @ R, np.eye(3), atol=1e-4), 'rotation is not right-handed')
    require((self.lens, len(self.coeffs)) in {('pinhole', 0), ('fisheye', 4), ('brown', 5)}, 'lens model and coefficients disagree')

  def project(self, points, *, parallel=False):
    """Project vehicle-frame points or far-field unit directions to pixels."""
    q = (points if parallel else points - self.center) @ self.vehicle_from_camera
    z = q[..., 2]
    u, v = np.moveaxis(q[..., :2] / np.maximum(z[..., None], 1e-6), -1, 0)
    if self.lens == 'fisheye':
      k1, k2, k3, k4 = self.coeffs
      r = np.hypot(u, v)
      t = np.arctan(r)
      td = t * (1 + t * t * (k1 + t * t * (k2 + t * t * (k3 + t * t * k4))))
      k = np.divide(td, r, out=np.ones_like(r), where=r > 1e-12)
      u, v = u * k, v * k
    if self.lens == 'brown':
      k1, k2, p1, p2, k3 = self.coeffs
      r2 = u * u + v * v
      k = 1 + r2 * (k1 + r2 * (k2 + k3 * r2))
      u, v = u * k + 2 * p1 * u * v + p2 * (r2 + 2 * u * u), v * k + p1 * (r2 + 2 * v * v) + 2 * p2 * u * v
    px = self.K[0, 0] * u + self.K[0, 1] * v + self.K[0, 2]
    py = self.K[1, 1] * v + self.K[1, 2]
    valid = (z > 1e-4) & (px >= 1) & (px <= self.width - 2) & (py >= 1) & (py <= self.height - 2)
    return np.where(valid, px, -1.0).astype('f'), np.where(valid, py, -1.0).astype('f'), valid


def load_rig(file):
  raw = json.loads(Path(file).read_text())
  require(raw['coordinate_system'] == 'forward-left-up' and raw['time_unit'] == 'ns', 'wrong coordinates or time units')
  cameras = {}
  for spec in raw['cameras']:
    cam = Camera(
      View[spec['role']],
      int(spec['width']),
      int(spec['height']),
      np.asarray(spec['K'], float),
      np.asarray(spec['vehicle_from_camera'], float),
      np.asarray(spec['center'], float),
      spec.get('lens', 'pinhole'),
      tuple(spec.get('coeffs', [])),
    )
    require(cam.view not in cameras, 'duplicate role')
    cameras[cam.view] = cam
  require(bool(cameras), 'empty rig')
  return cameras


class Alignment:
  """Offline nearest-timestamp pairing. Never repeat frames, extrapolate or hide a missing view."""

  def __init__(self, streams, tolerance_ns=25_000_000):
    require(tolerance_ns >= 0, 'negative tolerance')
    self.samples = {k: list(v) for k, v in streams.items()}
    self.limit = int(tolerance_ns)
    for key, ts in self.samples.items():
      require(isinstance(key, View) and all(isinstance(t, int) and t >= 0 for t in ts), 'bad source')
      require(all(a < b for a, b in itertools.pairwise(ts)), 'duplicate or reordered frames')
    self.cursors = dict.fromkeys(self.samples, -1)
    self.last = -1

  def at(self, ts):
    require(ts > self.last, 'reference timestamps must increase')
    self.last = ts
    result = {}
    for name, values in self.samples.items():
      i = bisect_left(values, ts)
      idx = [x for x in [i - 1, i] if self.cursors[name] < x < len(values)]
      if not idx:
        continue
      j = min(idx, key=lambda k: abs(values[k] - ts))
      if abs(values[j] - ts) <= self.limit:
        self.cursors[name] = j
        result[name] = (j, values[j])
    return result


def directions(width=3072, height=300):
  """Cylindrical far-field panorama, rear seam at the left and right edges."""
  a = (np.arange(width, dtype='d') + 0.5 - width / 2) * (2 * np.pi / width)
  z = (height / 2 - 0.5 - np.arange(height, dtype='d')) * (2 * np.pi / width)
  return np.stack(np.broadcast_arrays(np.cos(a), -np.sin(a), z[:, None]), axis=-1)


def ground(size=624, m_per_pixel=0.035):
  row, col = np.indices((size, size), dtype='d')
  return np.stack(((size * 0.5 - row - 0.5) * m_per_pixel, (size * 0.5 - col - 0.5) * m_per_pixel, np.zeros_like(row)), axis=-1)


class Projector:
  def __init__(self, cameras, points, *, parallel=False):
    self.shape = points.shape[:2]
    self.lookups = {}
    self.valid = {}
    self.cameras = cameras
    for role, cam in cameras.items():
      u, v, valid = cam.project(points, parallel=parallel)
      self.valid[role] = valid
      # Favor samples away from the edges. Keep the rear seam in separate tiles.
      margin = np.minimum.reduce([u, cam.width - 1 - u, v, cam.height - 1 - v])
      weight = np.where(valid, np.clip(margin / (0.1 * cam.width), 0.01, 1) ** 2, 0).astype('f')
      if not np.any(valid):
        continue
      self.lookups[role] = []
      for x in np.split(np.flatnonzero(valid.any(axis=0)), np.flatnonzero(np.diff(np.flatnonzero(valid.any(axis=0))) > 1) + 1):
        y = np.flatnonzero(valid[:, x].any(axis=1))
        sl = np.s_[y[0] : y[-1] + 1, x[0] : x[-1] + 1]
        self.lookups[role].append((sl, u[sl].copy(), v[sl].copy(), weight[sl].copy()))

  def render(self, frames):
    import cv2

    out = np.zeros((*self.shape, 3), dtype='f')
    weights = np.zeros(self.shape, dtype='f')
    for key, im in frames.items():
      c = self.cameras[key]
      require(im.dtype == np.uint8 and im.shape == (c.height, c.width, 3), 'wrong image dimensions')
      for sl, u, v, w in self.lookups.get(key, []):
        out[sl] += cv2.remap(im, u, v, cv2.INTER_LINEAR) * w[..., None]
        weights[sl] += w
    mask = weights > 0
    out /= np.where(mask, weights, 1.0)[..., None]
    out[~mask] = [26, 22, 18]
    return np.clip(out, 0, 255).astype('uint8'), mask
