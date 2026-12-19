"""Route-relative geometry for the simulator. Coordinates use metres, x forward and y left."""

import math
from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class Projection:
  s: float
  offset: float
  tangent: np.ndarray
  error: float


class Route:
  """Orthogonal projection onto line segments with an arc-length search window."""

  def __init__(self, points):
    path = np.asarray(points, dtype=float)
    if path.ndim != 2 or path.shape[1] < 2 or len(path) < 2 or not np.isfinite(path[:, :2]).all():
      raise ValueError("expected a finite route")
    path = path[:, :2]
    delta = np.diff(path, axis=0)
    length = np.linalg.norm(delta, axis=1)
    valid = length > 1.0e-6
    if not valid.any():
      raise ValueError("route has no length")
    self.start = path[:-1][valid]
    self.length = length[valid]
    self.unit = delta[valid] / self.length[:, None]
    self.cum = np.r_[0.0, np.cumsum(self.length)]
    self.total = float(self.cum[-1])

  def project(self, xy, *, near=None, span=60.0):
    p = np.asarray(xy, dtype=float)
    if p.shape != (2,) or not np.isfinite(p).all() or span <= 0:
      raise ValueError('bad query')
    lo = 0 if near is None else max(0, int(np.searchsorted(self.cum, near - span)) - 1)
    hi = len(self.unit) if near is None else min(len(self.unit), int(np.searchsorted(self.cum, near + span, side='right')))
    if lo >= hi:
      raise ValueError('no nearby segment')
    tangent = self.unit[lo:hi]
    diff = p - self.start[lo:hi]
    along = np.einsum('ij,ij->i', tangent, diff)
    distance = np.clip(along, 0, self.length[lo:hi])
    # Extend endpoints only, so traffic beyond a path endpoint is not pinned to it.
    if lo == 0:
      distance[0] = min(distance[0], along[0])
    if hi == len(self.unit):
      distance[-1] = max(distance[-1], along[-1])
    residual = diff - distance[:, None] * tangent
    squared = np.einsum('ij,ij->i', residual, residual)
    k = int(np.argmin(squared))
    left = tangent[k, 0] * residual[k, 1] - tangent[k, 1] * residual[k, 0]
    return Projection(float(self.cum[k + lo] + distance[k]), float(left), tangent[k], math.sqrt(squared[k]))

  def sample(self, s):
    i = int(np.clip(np.searchsorted(self.cum, s, side='right') - 1, 0, len(self.unit) - 1))
    return self.start[i] + self.unit[i] * (float(s) - self.cum[i]), self.unit[i]

  def relative(self, tracks, position, heading, speed, *, near=None):
    """Map vehicle-relative track centers and absolute velocities to a local curved road."""
    pos = np.asarray(position, dtype=float)
    c, s = math.cos(heading), math.sin(heading)
    rot = np.array([[c, -s], [s, c]])
    host = self.project(pos, near=near, span=22.0)
    arc_speed = float(speed * (rot[:, 0] @ host.tangent))
    converted = []
    for tr in tracks:
      if not all(math.isfinite(z) for z in (tr.x, tr.y, tr.vx, tr.vy)):
        continue
      current = self.project(pos + rot @ [tr.x, tr.y], near=host.s, span=max(10.0, min(62.0, 1.65 * tr.range_m + 4)))
      velocity = rot @ [tr.vx, tr.vy]
      vx = float(velocity @ current.tangent)
      vy = float(velocity @ [-current.tangent[1], current.tangent[0]])
      # Keep line-of-sight range and bearing for sorting, identity and visualization.
      converted.append(replace(tr, x=current.s - host.s, y=current.offset, vx=vx, vy=vy))
    return converted, arc_speed


def route_tracks(obs):
  route = obs.get('geometry')
  if route is None:
    route = Route(obs['route'])
  return route.relative(obs['bev_tracks'], obs['pos'], obs['heading'], obs['speed'], near=obs.get('ego_s'))


class RoadTracks:
  """Filter absolute road-frame velocity by identity, never carrying a missing ID into a new episode."""

  def __init__(self):
    self.history = {}

  def step(self, obs):
    vehicles, host_speed = route_tracks(obs)
    current = {}
    result = []
    for track in vehicles:
      v = np.array([track.vx, track.vy])
      if track.track_id in self.history:
        v = 0.75 * self.history[track.track_id] + 0.25 * v
      current[track.track_id] = v
      result.append(replace(track, vx=float(v[0]), vy=float(v[1])))
    self.history = current
    return result, max(0.0, host_speed)


def conflict(tr, v):
  """Assess longitudinal and lateral overlap at arrival, using only present estimates."""
  if tr.x <= 0.5 or tr.x > 48 or not tr.confirmed:
    return False, False
  walker = tr.tag == 'person'
  halfwidth = 1.7 if not walker else 1.65
  lateral = abs(tr.y)
  # Ignore objects projected across the endpoint of another road when far off this path.
  enter = 0.0 if lateral <= halfwidth else (lateral - halfwidth) / max(0.05, abs(tr.vy))
  time_at = tr.x / max(2.5, v)
  approaching = tr.y * tr.vy < -0.18 and enter <= min(3.6, time_at + 0.8)
  crossing = (walker or abs(tr.vy) > 2.5) and lateral <= 13.0 and (lateral <= halfwidth or approaching)
  approaching_lane = not walker and lateral < 3.8 and approaching and enter < 1.2 and abs(tr.vy) > 0.6
  return lateral <= halfwidth or approaching_lane, crossing


def lead_accel(tracks, v):
  """Simulation supervision. Smooth time-gap tracking with a closing-speed term."""
  best = None
  info = None
  for tr in tracks:
    inside, crossing = conflict(tr, v)
    if not inside and not crossing:
      continue
    # Never accelerate to catch a crossing actor. Continue at cruise when on a separate lane.
    speed = 0.0 if crossing else max(0.0, tr.vx)
    gap = tr.x - (5.4 if tr.tag == 'person' else 7.25)
    close = v - speed
    # Separate the equilibrium headway and distance needed to dissipate relative speed.
    delta = gap - 1.16 * v - close * max(0.0, close) / 5.2
    accel = float(np.clip(0.34 * delta - 0.79 * close, -3.5, 2.0))
    if gap < 0.3 and speed < 0.4:
      accel = -3.5
    if best is None or accel < best:
      best = accel
      info = {'kind': 'cross' if crossing else 'lead', 'arc_m': tr.x, 'offset_m': tr.y, 'id': tr.track_id}
  return best, info


ROAD_DIM = 15


def encode_road(tracks, v, k=12):
  """No labels or simulator fields. First 9 inputs are compatible with the earlier 9-channel encoding."""
  out = np.zeros((k, ROAD_DIM), np.float32)
  mask = np.zeros(k, bool)
  ranked = sorted((tr for tr in tracks if tr.confirmed), key=lambda tr: (not any(conflict(tr, v)), tr.range_m))
  for i, tr in enumerate(ranked[:k]):
    mask[i] = True
    inside, crossing = conflict(tr, v)
    dv = v - tr.vx
    out[i] = (
      tr.x / 45,
      tr.y / 10,
      tr.vx / 15,
      tr.vy / 10,
      tr.range_m / 45,
      float(inside),
      max(dv, 0.0) / 15,
      min(2.0, max(0.0, dv) / max(1.0, tr.x)) if tr.x > 1.0 else 0.0,
      min(10, tr.hits) / 10.0,
      float(crossing),
      float(tr.tag == 'person'),
      float(np.clip((tr.x - 7.0 - 1.2 * v) / 15.0, -2.0, 2.0)),
      float(np.clip(dv / 10.0, -2.0, 2.0)),
      min(1.0, (getattr(tr, 'sigma_m', None) or 0.0) / 5.0),
      min(1.0, tr.misses / 3.0),
    )
  return out, mask
