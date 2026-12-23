"""Wide-angle corrections to the frozen lens model in rig.py.

A lens polynomial is only usable up to its first turning point. Beyond it, rays from
far outside the view land on pixels that already belong to rays near the center.
"""

from functools import cached_property
import math

import numpy as np

from . import rig
from .rig import require


def _radial(coeffs, r):
  """Value and slope of r * (1 + k1 r^2 + k2 r^4 + ...)."""
  value, slope, power = 1.0, 1.0, 1.0
  for i, k in enumerate(coeffs, 1):
    power = power * r * r
    value += k * power
    slope += (2 * i + 1) * k * power
  return r * value, slope


class Camera(rig.Camera):
  @cached_property
  def radial(self):
    """Coefficients in powers of r^2, for the ray angle (fisheye) or its tangent (Brown)."""
    if self.lens == 'brown':
      k1, k2, _, _, k3 = self.coeffs
      return k1, k2, k3
    return self.coeffs

  @cached_property
  def limit(self):
    """First turning point of the lens polynomial. A fisheye here never reaches 90 degrees."""
    slope = [(2 * i + 1) * k for i, k in enumerate(self.radial, 1)]
    roots = np.roots([*slope[::-1], 1.0])
    turns = [math.sqrt(z.real) for z in roots if abs(z.imag) < 1e-9 * abs(z) and z.real > 0]
    return min(turns + [math.pi / 2 if self.lens == 'fisheye' else math.inf])

  def project(self, points, *, parallel=False):
    px, py, valid = super().project(points, parallel=parallel)
    if self.lens != 'pinhole':
      q = (points if parallel else points - self.center) @ self.vehicle_from_camera
      r = np.hypot(q[..., 0], q[..., 1]) / np.maximum(q[..., 2], 1e-6)
      valid = valid & ((np.arctan(r) if self.lens == 'fisheye' else r) < self.limit)
    return np.where(valid, px, -1.0).astype('f'), np.where(valid, py, -1.0).astype('f'), valid


def load_rig(file):
  return {role: Camera(**vars(cam)) for role, cam in rig.load_rig(file).items()}


def _invert(coeffs, target, limit):
  """Newton steps for the radius on the rising part of the polynomial, kept inside a shrinking bracket."""
  if target >= _radial(coeffs, limit)[0]:
    return None
  low, high = 0.0, limit
  r = min(target, limit / 2)
  for _ in range(60):
    value, slope = _radial(coeffs, r)
    if abs(value - target) < 1e-10:
      return r
    low, high = (r, high) if value < target else (low, r)
    r = r + (target - value) / slope if slope > 0 else low
    if not low < r < high:
      r = (low + high) / 2
  return None


def undistort(camera, px, py):
  """Normalized pinhole coordinates of a pixel, or None if the lens has no ray there."""
  v = float((py - camera.K[1, 2]) / camera.K[1, 1])
  u = float((px - camera.K[0, 2] - camera.K[0, 1] * v) / camera.K[0, 0])
  if camera.lens == 'pinhole':
    return u, v
  require(isinstance(camera, Camera), 'load the rig through lens.load_rig')
  distorted = math.hypot(u, v)
  if camera.lens == 'fisheye':
    angle = _invert(camera.radial, distorted, camera.limit)
    if angle is None:
      return None
    scale = math.tan(angle) / distorted if distorted > 1e-12 else 1.0
    return u * scale, v * scale
  _, _, p1, p2, _ = camera.coeffs
  limit = camera.limit
  if math.isinf(limit):
    limit = 1.0
    while _radial(camera.radial, limit)[0] <= distorted:
      limit *= 2
  # Start from the answer without the small tangential terms, and never step past the turning point.
  start = _invert(camera.radial, distorted, limit)
  scale = (0.99 * limit if start is None else start) / distorted if distorted > 1e-12 else 1.0
  x, y = u * scale, v * scale
  for _ in range(40):
    r = math.hypot(x, y)
    value, slope = _radial(camera.radial, r)
    k = value / r if r > 1e-9 else 1.0
    dk = (slope - k) / (r * r) if r > 1e-9 else 0.0
    error = np.array([
      x * k + 2 * p1 * x * y + p2 * (r * r + 2 * x * x) - u,
      y * k + p1 * (r * r + 2 * y * y) + 2 * p2 * x * y - v,
    ])
    if np.abs(error).max() < 1e-10:
      return float(x), float(y)
    cross = x * y * dk + 2 * p1 * x + 2 * p2 * y
    jacobian = np.array([[k + x * x * dk + 2 * p1 * y + 6 * p2 * x, cross], [cross, k + y * y * dk + 6 * p1 * y + 2 * p2 * x]])
    if abs(np.linalg.det(jacobian)) < 1e-12:
      return None
    step = np.linalg.solve(jacobian, error)
    while math.hypot(x - step[0], y - step[1]) >= camera.limit:
      step = step / 2
    x, y = x - step[0], y - step[1]
  return None
