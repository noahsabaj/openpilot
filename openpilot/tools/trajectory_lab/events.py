"""Offline AV2 challenge. Geometry only. Road users follow recorded paths regardless of forecasts."""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pyarrow.feather as ft
from scipy.spatial.transform import Rotation

# This proxy box is a study definition. It does not reproduce a specific vehicle.
LENGTH, WIDTH, OFFSET = 4.5, 1.8, 1.3
ROAD_USERS = frozenset(
  '''ARTICULATED_BUS BICYCLE BICYCLIST BOX_TRUCK BUS DOG LARGE_VEHICLE MOTORCYCLE MOTORCYCLIST PEDESTRIAN
  RAILED_VEHICLE REGULAR_VEHICLE SCHOOL_BUS STROLLER TRUCK TRUCK_CAB VEHICULAR_TRAILER WHEELCHAIR WHEELED_DEVICE WHEELED_RIDER'''.split()
)
PANEL_SIZES = {'stop': 24, 'depart': 20, 'conflict': 12, 'control': 8}


def cols(table, *names):
  return np.column_stack([table[k].to_numpy() for k in names])


def angles(table):
  r = Rotation.from_quat(cols(table, 'qx', 'qy', 'qz', 'qw')).as_matrix()
  return np.arctan2(r[:, 1, 0], r[:, 0, 0])


def forward(yaw):
  return np.stack((np.cos(yaw), np.sin(yaw)), axis=-1)


def rotate(xy, yaw):
  x, y = np.moveaxis(xy, -1, 0)
  return np.stack([x * np.cos(yaw) - y * np.sin(yaw), x * np.sin(yaw) + y * np.cos(yaw)], axis=-1)


def intersects(pred, yaw, obj, heading, sizes, length=LENGTH, width=WIDTH, offset=OFFSET):
  """2D separating axis theorem for paired rectangles in a shared coordinate system."""
  delta = obj - pred - offset * forward(yaw)
  length2, width2 = sizes.T
  dc, ds = np.abs(np.cos(heading - yaw)), np.abs(np.sin(heading - yaw))
  u, v = np.abs(rotate(delta, -yaw)).T
  a, b = np.abs(rotate(delta, -heading)).T
  return (
    (2 * u <= length + length2 * dc + width2 * ds)
    & (2 * v <= width + width2 * dc + length2 * ds)
    & (2 * a <= length2 + length * dc + width * ds)
    & (2 * b <= width2 + width * dc + length * ds)
  )


def path_yaw(steps):
  """Heading held on steps shorter than 20 cm. No turning in place."""
  out = []
  yaw = 0.0
  for a, b in np.diff(np.vstack(([0.0, 0.0], steps)), axis=0):
    if np.hypot(a, b) >= 0.2:
      yaw = np.arctan2(b, a)
    out.append(yaw)
  return np.array(out)


@dataclass(frozen=True)
class Actors:
  t: np.ndarray
  center: np.ndarray
  yaw: np.ndarray
  sizes: np.ndarray
  labels: np.ndarray
  ids: np.ndarray

  def clips(self, path, *, length=LENGTH, width=WIDTH, offset=OFFSET):
    """Piecewise linear path, piecewise constant yaw, sampled at label timestamps."""
    if np.shape(path) != (5, 2) or not np.isfinite(path).all():
      raise ValueError('invalid path')
    q = np.arange(6)
    p = np.column_stack([np.interp(self.t, q, x) for x in np.vstack(([0.0, 0.0], path)).T])
    yaw = path_yaw(path)[np.clip(np.ceil(self.t).astype(int) - 1, 0, 4)]
    return intersects(p, yaw, self.center, self.yaw, self.sizes, length, width, offset)

  def overlaps(self, path, **kw):
    return bool(self.clips(path, **kw).any())


class Scene:
  """Keep nanosecond timestamps as integers before subtracting each recording's origin."""

  def __init__(self, folder: Path):
    poses = ft.read_table(folder / 'city_SE3_egovehicle.feather')
    ticks = poses['timestamp_ns'].to_numpy()
    self.epoch = int(ticks[0])
    self.t = (ticks - self.epoch) * 1e-9
    self.p = cols(poses, 'tx_m', 'ty_m')
    self.yaw = np.unwrap(angles(poses))
    if not (np.all(np.diff(self.t) > 0) and np.diff(self.t).max() < 0.08):
      raise ValueError('bad pose clock')
    a = ft.read_table(folder / 'annotations.feather')
    keep = np.isin(a['category'].to_numpy(), list(ROAD_USERS)) & (np.abs(a['tz_m'].to_numpy()) < 3.0)
    self.sweeps = (np.unique(a['timestamp_ns'].to_numpy()) - self.epoch) * 1e-9
    self.at = (a['timestamp_ns'].to_numpy()[keep] - self.epoch) * 1e-9
    heading = np.interp(self.at, self.t, self.yaw)
    self.ap = self.pos(self.at) + rotate(cols(a, 'tx_m', 'ty_m')[keep], heading)
    self.ah = heading + angles(a)[keep]
    self.size = cols(a, 'length_m', 'width_m')[keep]
    self.labels = a['category'].to_numpy()[keep]
    self.ids = a['track_uuid'].to_numpy()[keep]

  def seconds(self, stamp):
    return (stamp - self.epoch) * 1e-9

  def pos(self, q):
    return np.stack([np.interp(q, self.t, c) for c in self.p.T], axis=-1)

  def speed(self, q):
    return np.linalg.norm(self.pos(q + 0.25) - self.pos(q - 0.25), axis=-1) * 2.0

  def local(self, t0, points):
    # EV has y left. All challenge files use right positive.
    return rotate(points - self.pos(t0), -np.interp(t0, self.t, self.yaw)) * [1.0, -1.0]

  def path(self, t0):
    return self.local(t0, self.pos(t0 + np.arange(1.0, 6.0)))

  def actors(self, t0):
    k = (self.at > t0) & (self.at <= t0 + 5.0)
    return Actors(self.at[k] - t0, self.local(t0, self.ap[k]), np.interp(t0, self.t, self.yaw) - self.ah[k], self.size[k], self.labels[k], self.ids[k])

  def has_labels(self, t0):
    included = self.sweeps[(self.sweeps > t0) & (self.sweeps <= t0 + 5)]
    return len(included) >= 48 and np.diff(np.r_[t0, included, t0 + 5]).max() < 0.13

  def baseline(self, t0):
    # Privileged past-only comparison using the preceding half second.
    v = self.speed(t0 - 0.25)
    return np.column_stack([np.arange(1.0, 6.0) * v, np.zeros(5)])

  def candidates(self, timestamps):
    ticks = np.asarray(timestamps, dtype='int64')
    ix = np.arange(45, len(ticks) - 108, 5)
    t = self.seconds(ticks[ix])
    s = self.speed(t)
    end = self.speed(t + 4.5)
    is_stop = (s >= 3) & (self.speed(t + 4.0) < 0.65) & (end < 0.45) & (self.speed(t + 5) < 0.45)
    starts = (s < 0.5) & (self.speed(t - 0.75) < 0.4) & (self.speed(t + 1.0) > 0.5) & (self.speed(t + 4.0) > 2.0)
    valid = np.array([self.has_labels(t0) and np.max(abs(np.diff(ticks[j - 40 : j + 1]) * 1e-6 - 50)) < 2 for t0, j in zip(t, ix, strict=True)])
    out = {}
    for key, mask, quality in [('stop', is_stop, s), ('depart', starts, t)]:
      eligible = np.flatnonzero(mask & valid)
      if len(eligible):
        j = eligible[np.argmax(quality[eligible])]
        out[key] = int(ix[j])
    for j in np.flatnonzero(valid & (s > 3.0)):
      a = self.actors(t[j])
      if a.overlaps(self.path(t[j])):
        continue
      baseline = self.baseline(t[j])
      gaps = a.clips(baseline)
      if gaps.any() and len(np.unique(a.t[gaps])) >= 2 and 'conflict' not in out:
        out['conflict'] = int(ix[j])
      if not gaps.any() and abs(s[j] - end[j]) < 1.5 and 'control' not in out:
        out['control'] = int(ix[j])
      if 'conflict' in out and 'control' in out:
        break
    return out


def pick(candidates):
  rng = np.random.default_rng(31029)
  available = set(candidates)
  chosen = []
  for panel, n in PANEL_SIZES.items():
    keys = sorted(k for k in available if panel in candidates[k])
    for key in rng.permutation(keys)[:n].tolist():
      chosen.append((key, candidates[key][panel], panel))
      available.remove(key)
  rng.shuffle(chosen)
  return {f'E{i + 1:02d}': {'record': key, 'anchor': j, 'group': panel} for i, (key, j, panel) in enumerate(chosen)}
