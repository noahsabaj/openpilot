"""Multi-camera packing and 360° surround_lab BEV bridge for MetaDrive 0.5.0."""

from __future__ import annotations

import math

import cv2
import numpy as np
from PIL import Image

from openpilot.tools.surround_lab.bev import BevTracker, FusedObject, evaluate_sidecar
from openpilot.tools.surround_lab.rig import View


def rgb_to_openpilot_yuv6(rgb_hwc: np.ndarray) -> np.ndarray:
  """Pack a (256, 512, 3) uint8 RGB image into openpilot's (6, 128, 256) uint8 YCbCr 4:2:0 tensor.

  Exact inverse of `trajectory_lab.packets.rgb()`.
  """
  if rgb_hwc.shape != (256, 512, 3) or rgb_hwc.dtype != np.uint8:
    rgb_hwc = cv2.resize(np.asarray(rgb_hwc, dtype=np.uint8), (512, 256), interpolation=cv2.INTER_AREA)
  ycbcr = np.asarray(Image.fromarray(rgb_hwc, mode='RGB').convert('YCbCr'), dtype=np.uint8)
  y = ycbcr[:, :, 0]
  u = ycbcr[:, :, 1].astype(np.uint16)
  v = ycbcr[:, :, 2].astype(np.uint16)
  out = np.empty((6, 128, 256), dtype=np.uint8)
  out[0] = y[0::2, 0::2]
  out[1] = y[1::2, 0::2]
  out[2] = y[0::2, 1::2]
  out[3] = y[1::2, 1::2]
  out[4] = ((u[0::2, 0::2] + u[1::2, 0::2] + u[0::2, 1::2] + u[1::2, 1::2] + 2) // 4).astype(np.uint8)
  out[5] = ((v[0::2, 0::2] + v[1::2, 0::2] + v[0::2, 1::2] + v[1::2, 1::2] + 2) // 4).astype(np.uint8)
  return out


def extract_upper_fov_rgb(rgb_hwc: np.ndarray, size_wh: tuple[int, int] = (256, 96)) -> np.ndarray:
  """Extract the upper 65% of the frame for overhead traffic-light and far-field perception."""
  h = rgb_hwc.shape[0]
  crop = rgb_hwc[: int(round(h * 0.65)), :, :]
  return cv2.resize(crop, size_wh, interpolation=cv2.INTER_AREA).astype(np.uint8)


def _bearing_to_view(bearing_deg: float) -> View:
  b = bearing_deg % 360.0
  if b <= 25.0 or b >= 335.0:
    return View.FRONT
  if 25.0 < b <= 70.0:
    return View.FRONT_RIGHT
  if 70.0 < b <= 115.0:
    return View.RIGHT
  if 115.0 < b <= 180.0:
    return View.REAR_RIGHT
  if 180.0 < b <= 245.0:
    return View.REAR_LEFT
  if 245.0 < b <= 290.0:
    return View.LEFT
  return View.FRONT_LEFT


def detect_signal_color_from_rgb(rgb_road: np.ndarray, rgb_wide: np.ndarray) -> dict[str, float]:
  """Fast deterministic upper-frame red/yellow/green signal indicator detector (20 Hz < 0.3 ms)."""
  scores = {'red': 0.0, 'yellow': 0.0, 'green': 0.0}
  for img, weight in ((rgb_road, 1.0), (rgb_wide, 0.7)):
    h = img.shape[0]
    upper = img[: int(h * 0.58), :, :].astype(np.float32) / 255.0
    r, g, b = upper[..., 0], upper[..., 1], upper[..., 2]
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    sat = (mx - mn) / (mx + 1e-4)
    red = ((r > 0.68) & (g < 0.32) & (b < 0.32) & (sat > 0.55)).sum()
    yel = ((r > 0.72) & (g > 0.62) & (b < 0.28) & (sat > 0.55)).sum()
    grn = ((g > 0.62) & (g - r > 0.20) & (g - b > 0.16) & (sat > 0.42)).sum()
    scores['red'] = max(scores['red'], float(red) * weight)
    scores['yellow'] = max(scores['yellow'], float(yel) * weight)
    scores['green'] = max(scores['green'], float(grn) * weight)
  return scores


class SimBEVBridge:
  """Feeds 360° surrounding simulation actors into the real `surround_lab.bev.BevTracker`."""

  def __init__(self, *, max_range_m: float = 45.0, min_hits: int = 2, max_misses: int = 3, noise_std_m: float = 0.12, seed: int = 0):
    self.max_range_m = max_range_m
    self.noise_std_m = noise_std_m
    self._rng = np.random.default_rng(seed)
    self.tracker = BevTracker(min_hits=min_hits, max_misses=max_misses)

  def reset(self, seed: int = 0) -> None:
    self._rng = np.random.default_rng(seed)
    self.tracker = BevTracker(min_hits=self.tracker.min_hits, max_misses=self.tracker.max_misses)

  def step(self, timestamp_ns: int, ego_pos: tuple[float, float], ego_heading: float, ego_speed: float, actors: list[dict], plan_xy=None):
    c, s = math.cos(ego_heading), math.sin(ego_heading)
    world_r = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    world_t = np.array([ego_pos[0], ego_pos[1], 0.0], dtype=float)

    observations = []
    for act in actors:
      dx = float(act['x']) - float(ego_pos[0])
      dy = float(act['y']) - float(ego_pos[1])
      ex = c * dx + s * dy
      ey = -s * dx + c * dy
      rng = math.hypot(ex, ey)
      if rng < 1.2 or rng > self.max_range_m:
        continue
      if self.noise_std_m > 0.0:
        ex += float(self._rng.normal(0.0, self.noise_std_m))
        ey += float(self._rng.normal(0.0, self.noise_std_m))
      bearing = math.degrees(math.atan2(-ey, ex)) % 360.0
      observations.append(
        FusedObject(
          tag=act.get('tag', 'vehicle'),
          x=ex,
          y=ey,
          confidence=float(act.get('confidence', 0.92)),
          roles=(_bearing_to_view(bearing),),
          votes=1,
        )
      )

    tracks = self.tracker.step(timestamp_ns, observations, ego_pose=(world_r, world_t))
    alerts = evaluate_sidecar(tracks, plan_xy=plan_xy, ego_vx_mps=ego_speed)
    return tracks, alerts
