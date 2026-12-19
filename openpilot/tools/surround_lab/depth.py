"""Passive object depth from calibrated RGB, ego motion and short, uncertain tracks.

Only pixel boxes, calibration and local odometry are inputs. No annotation or
simulator imports. The covariance is a model of measurement error, not a guarantee.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from .bev import DEFAULT_EGO_FOOTPRINT, DEFAULT_MAX_SPEED, EgoTrack, _undistort_pixel
from .detector import GROUPS
from .rig import View, require


@dataclass(frozen=True)
class Measurement:
  tag: str
  point: np.ndarray
  covariance: np.ndarray
  roles: tuple[View, ...]
  confidence: float
  truncated: bool = False
  disagreement_m: float = 0.0

  @property
  def x(self):
    return float(self.point[0])

  @property
  def y(self):
    return float(self.point[1])

  @property
  def sigma_m(self):
    return math.sqrt(float(np.trace(self.covariance)) / 2)


def _ray(cam, u, v):
  nx, ny = _undistort_pixel(cam, u, v)
  return cam.vehicle_from_camera @ np.array([nx, ny, 1.0])


def estimate(cam, box, label, confidence, *, ground_z=0.0, max_range=45.0, ego_box=DEFAULT_EGO_FOOTPRINT):
  """Fuse bottom-ray depth with vertical angular extent and approximate footprint.

  The size prior describes a visible object class, not its true dimensions. A
  truncated lower edge cannot reliably locate the contact point. A truncated
  upper edge cannot reliably measure height.
  """
  x1, y1, x2, y2 = map(float, box)
  require(np.isfinite([x1, y1, x2, y2, confidence]).all() and 0 <= confidence <= 1, 'invalid detection')
  require(0 <= x1 < x2 <= cam.width and 0 <= y1 < y2 <= cam.height, 'bounds outside calibration')
  tag = GROUPS.get(label)
  camera_height = float(cam.center[2] - ground_z)
  require(0.1 < camera_height < 5.0, 'invalid ground calibration')
  if tag is None or y2 - y1 < 4:
    return None
  bottom_clipped = y2 >= cam.height - 1.0
  top_clipped = y1 <= 1.0
  side_clipped = x1 <= 1.0 or x2 >= cam.width - 1.0
  # A box cut off at the bottom is unobservable from size and contact alone.
  if bottom_clipped:
    return None
  u = (x1 + x2) * 0.5
  bottom, top = _ray(cam, u, y2), _ray(cam, u, y1)
  norm = math.hypot(*bottom[:2])
  if norm <= 1e-6 or math.hypot(*top[:2]) <= 1e-6:
    return None
  direction = bottom[:2] / norm
  b = bottom[2] / norm
  a = top[2] / math.hypot(*top[:2])
  height, extent, size_frac = {
    'car': (1.60, 1.85, 0.16),
    'person': (1.69, 0.08, 0.12),
    'truck': (2.65, 2.45, 0.32),
    'bus': (3.2, 3.1, 0.20),
  }[label]
  if b >= -0.004:
    return None
  ground = float(-camera_height / b)
  if ground > max_range * 2:
    return None
  # Ground contact is usually nearer than the center of a 3D vehicle box.
  zg = ground + extent
  pixels = max(1.5, (1.0 - confidence) * 4.0)
  sg = 0.22 + 0.036 * ground + pixels * ground**2 / (cam.K[1, 1] * max(0.45, camera_height))
  distance, spread, diff = zg, sg, 0.0
  if not top_clipped and a - b > 0.004:
    zh = height / (a - b) + 0.66 * extent
    sh = 0.3 + zh * (size_frac + pixels / (y2 - y1))
    diff = abs(zg - zh)
    # A tall image box can contain reflections, a trailer or several people.
    # Reduce its weight if the two measurements are grossly inconsistent.
    sh *= 1.0 + max(0.0, diff / (sg + sh) - 1.5)
    w = sg**2 / (sg**2 + sh**2)
    distance = zg + w * (zh - zg)
    spread = math.hypot(sg * sh / math.hypot(sg, sh), min(diff * 0.23, 0.35 * distance))
  truncated = side_clipped or top_clipped
  pt = cam.center[:2] + direction * distance
  if not np.isfinite(pt).all() or not 1.0 <= math.hypot(*pt) <= max_range:
    return None
  if ego_box is not None:
    x0, x3, y0, y3 = ego_box
    if x0 <= pt[0] <= x3 and y0 <= pt[1] <= y3:
      return None
  radial = (spread**2 + (0.47 if tag == 'vehicle' else 0.15) ** 2) ** 0.5
  tangential = (0.4 if tag == 'vehicle' else 0.17) + 0.018 * distance
  if truncated:
    radial *= 1.6
    tangential += min(2.0, distance * (x2 - x1) / cam.K[0, 0] * 0.35)
  scale = 1.0 + 0.45 * (1.0 - confidence)
  cov = scale**2 * (np.eye(2) * tangential**2 + (radial**2 - tangential**2) * np.outer(direction, direction))
  return Measurement(tag, pt, cov, (cam.view,), confidence, truncated, diff)


def lift(cameras, packets, *, min_score=0.35, ground_z=0.0, max_range=45.0, ego_box=DEFAULT_EGO_FOOTPRINT):
  output = []
  for role, cam in cameras.items():
    if role.name not in packets:
      continue
    require(cam.view == role, 'mismatched camera')
    for det in packets[role.name]['detections']:
      conf = float(det['confidence'])
      require(0 <= conf <= 1.0, 'invalid detector score')
      if conf < min_score:
        continue
      m = estimate(cam, det['box'], det['label'], conf, ground_z=ground_z, max_range=max_range, ego_box=ego_box)
      if m is not None:
        output.append(m)
  return output


def _combine(a, b):
  # Correlated camera errors (same contact plane, size prior) set a floor on uncertainty.
  wa = np.linalg.inv(a.covariance)
  wb = np.linalg.inv(b.covariance)
  cov = np.linalg.inv(wa + wb)
  mean = cov @ (wa @ a.point + wb @ b.point)
  d = a.point - b.point
  cov = 1.32 * cov + 0.12 * np.outer(d, d)
  return Measurement(
    a.tag,
    mean,
    cov,
    tuple(sorted(a.roles + b.roles)),
    max(a.confidence, b.confidence),
    a.truncated and b.truncated,
    max(a.disagreement_m, b.disagreement_m),
  )


def fuse(measurements):
  out = []
  for m in sorted(measurements, key=lambda z: (z.sigma_m, -z.confidence, z.roles)):
    best = 6.0
    idx = None
    for i, prior in enumerate(out):
      if prior.tag != m.tag or not set(prior.roles).isdisjoint(m.roles):
        continue
      diff = m.point - prior.point
      cap = 3.35 if m.tag == 'vehicle' else 1.1
      if diff @ diff > cap**2:
        continue
      score = float(diff @ np.linalg.solve(prior.covariance + m.covariance, diff))
      if score < best:
        idx, best = i, score
    if idx is None:
      out.append(m)
    else:
      out[idx] = _combine(out[idx], m)
  return out


@dataclass
class State:
  key: int
  tag: str
  mean: np.ndarray
  cov: np.ndarray
  seen_ns: int
  confidence: float
  roles: tuple[View, ...]
  hits: int = 1
  misses: int = 0
  hidden: bool = False
  measurement_sigma: float = 0.0


def _occluded(point, nearby):
  # Angular overlap from the host center is evidence of possible occlusion, not proof.
  distance = math.hypot(*point)
  if distance < 2:
    return False
  unit = point / distance
  for m in nearby:
    d = unit @ m.point
    if 1.0 < d < distance - 1.5 and math.hypot(*(m.point - d * unit)) < (0.95 if m.tag == 'vehicle' else 0.28):
      return True
  return False


class MotionFilter:
  """Pose-compensated constant-velocity Kalman tracker with bounded coasting.

  observations=None means an intervening odometry tick. An empty observation
  list means a camera exposure was processed and no supported objects were found.
  """

  def __init__(self):
    self.states = []
    self.timestamp = None
    self.next_id = 1

  def step(self, ns, observations, pose):
    require(type(ns) is int and ns >= 0 and (self.timestamp is None or ns > self.timestamp), 'non-monotonic timestamp')
    r, t = map(np.asarray, pose)
    require(
      r.shape == (3, 3)
      and t.shape == (3,)
      and np.isfinite(r).all()
      and np.isfinite(t).all()
      and np.linalg.det(r) > 0.99
      and np.allclose(r @ r.T, np.eye(3), atol=1.0e-4),
      'invalid odometry',
    )
    theta = math.atan2(r[1, 0], r[0, 0])
    c, s = math.cos(theta), math.sin(theta)
    rot = np.array([[c, -s], [s, c]])
    shift = t[:2]
    dt = (ns - self.timestamp) * 1.0e-9 if self.timestamp is not None else 0.0
    self.timestamp = ns
    F = np.eye(4)
    F[0, 2] = F[1, 3] = dt
    G = np.array([[0.5 * dt**2, 0], [0, 0.5 * dt**2], [dt, 0], [0, dt]])
    self.states = [v for v in self.states if self._alive(v, ns)]
    for tr in self.states:
      tr.mean = F @ tr.mean
      tr.cov = F @ tr.cov @ F.T + (G @ G.T) * (4.0 if tr.tag == 'vehicle' else 2.8) ** 2 + np.diag([0.03, 0.03, 1.0, 1.0]) * dt
    if observations is not None:
      self._correct(ns, observations, rot, shift)
    self.states = [v for v in self.states if self._alive(v, ns)]
    result = []
    for tr in self.states:
      xy = rot.T @ (tr.mean[:2] - shift)
      vel = rot.T @ tr.mean[2:]
      d = math.hypot(*xy)
      if d > 48:
        continue
      age = (ns - tr.seen_ns) * 1e-9
      # Road slope, box size and camera errors recur across frames. Averaging
      # observations cannot remove this correlated component of the position error.
      floor = 0.52 if tr.tag == 'person' else 0.5
      sigma = math.sqrt(float(np.trace(tr.cov[:2, :2])) / 2 + floor**2 + (0.74 * tr.measurement_sigma) ** 2)
      result.append(
        EgoTrack(
          tr.key,
          tr.tag,
          float(xy[0]),
          float(xy[1]),
          float(vel[0]),
          float(vel[1]),
          d,
          math.degrees(math.atan2(-xy[1], xy[0])) % 360,
          tr.confidence * math.exp(-1.4 * age),
          tr.hits,
          tr.misses,
          tr.hits >= 2,
          tr.roles,
          sigma_m=sigma,
          age_s=age,
          visibility='occluded' if tr.hidden else ('predicted' if age else 'observed'),
        )
      )
    return result

  @staticmethod
  def _alive(tr, ns):
    timeout = 0.25 if tr.hits < 2 else (0.85 if tr.hidden else 0.55)
    return ns - tr.seen_ns <= round(1.0e9 * timeout)

  def _correct(self, ns, ms, rot, shift):
    points = [rot @ m.point + shift for m in ms]
    covs = [rot @ m.covariance @ rot.T for m in ms]
    cost = np.full((len(self.states), len(ms)), 1.0e6)
    for i, tr in enumerate(self.states):
      for j, m in enumerate(ms):
        if tr.tag != m.tag:
          continue
        diff = points[j] - tr.mean[:2]
        if diff @ diff > (8.0 if tr.tag == 'vehicle' else 2.5) ** 2:
          continue
        cov = tr.cov[:2, :2] + covs[j]
        d2 = float(diff @ np.linalg.solve(cov, diff))
        if d2 < 11.83:
          cost[i, j] = d2 + math.log(max(1.0e-6, float(np.linalg.det(cov))))
    taken = set()
    used = set()
    for i, j in zip(*linear_sum_assignment(cost), strict=True):
      if cost[i, j] >= 1.0e6:
        continue
      tr = self.states[i]
      m = ms[j]
      k = np.linalg.solve(tr.cov[:2, :2] + covs[j], tr.cov[:2, :]).T
      tr.mean += k @ (points[j] - tr.mean[:2])
      a = np.eye(4)
      a[:, :2] -= k
      tr.cov = a @ tr.cov @ a.T + k @ covs[j] @ k.T
      speed = math.hypot(*tr.mean[2:])
      if speed > DEFAULT_MAX_SPEED[tr.tag]:
        tr.mean[2:] *= DEFAULT_MAX_SPEED[tr.tag] / speed
      tr.roles = m.roles
      tr.confidence = m.confidence
      tr.measurement_sigma = 0.65 * tr.measurement_sigma + 0.35 * m.sigma_m
      tr.hits += 1
      tr.seen_ns = ns
      tr.misses = 0
      tr.hidden = False
      taken.add(j)
      used.add(i)
    for i, tr in enumerate(self.states):
      if i not in used:
        tr.misses += 1
        tr.hidden = _occluded(rot.T @ (tr.mean[:2] - shift), ms)
    for j, m in enumerate(ms):
      if j in taken:
        continue
      cov = np.diag([0.0, 0.0, 100.0, 100.0]) if m.tag == 'vehicle' else np.diag([0.0, 0.0, 4.0, 4.0])
      cov[:2, :2] = covs[j]
      self.states.append(
        State(self.next_id, m.tag, np.r_[points[j], 0.0, 0.0], cov, ns, m.confidence, m.roles, measurement_sigma=m.sigma_m)
      )
      self.next_id += 1
