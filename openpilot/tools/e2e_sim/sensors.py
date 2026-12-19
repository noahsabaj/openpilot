"""Fixed synchronized MetaDrive cameras and reproducible image-space stressors.

A rig only takes calibration, RGB, and the ego pose across the perception boundary.
The seven views share an exposure, with no additional simulation steps between them.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
from metadrive.component.sensors.rgb_camera import RGBCamera

from openpilot.tools.surround_lab.rig import Camera, View, require

# Heading (positive left), downward pitch, horizontal FOV and local offset (forward, left).
# Keep the original front wide view for paired tests, overlapping front quarters have more telephoto detail.
MOUNTS = {
  View.FRONT: (0, 0, 120, 0.0, 0.0),
  View.FRONT_LEFT: (40, -6, 92, 0.6, 0.48),
  View.LEFT: (92, -9, 88, 0.0, 0.65),
  View.REAR_LEFT: (151, -6, 90, -1.0, 0.50),
  View.REAR_RIGHT: (-151, -6, 90, -1.0, -0.50),
  View.RIGHT: (-92, -9, 88, 0.0, -0.65),
  View.FRONT_RIGHT: (-40, -6, 92, 0.6, -0.48),
}


def sensor_name(role):
  return 'rgb_wide' if role == View.FRONT else 'ring_' + role.name.lower()


def calibration(role, size, height, fov):
  yaw, pitch, _, x, y = MOUNTS[role]
  w, h = size
  yaw, pitch = map(math.radians, (yaw, pitch))
  fwd = np.array([math.cos(yaw), math.sin(yaw), 0.0])
  up = np.array([0.0, 0.0, 1.0])
  right = np.cross(fwd, up)
  axis = math.cos(pitch) * fwd + math.sin(pitch) * up
  rotation = np.column_stack((right, np.cross(axis, right), axis))
  fx, fy = (span / (2 * math.tan(math.radians(deg) / 2)) for span, deg in zip(size, fov, strict=True))
  return Camera(role, w, h, np.array([[fx, 0.0, w / 2], [0.0, fy, h / 2], [0.0, 0.0, 1.0]]), rotation, np.array([x, y, height]))


def stress_rgb(image, spec, frame, role):
  """Synthetic exposure changes, haze and rain streaks. No tire or physics changes."""
  exposure = getattr(spec, 'exposure', 1.0)
  weather = getattr(spec, 'weather', 'clear')
  severity = getattr(spec, 'severity', 0.0)
  if exposure == 1.0 and weather == 'clear':
    return image
  require(weather in ('clear', 'haze', 'rain') and 0 < exposure < 2 and 0 <= severity <= 1, 'invalid visibility')
  h, w = image.shape[:2]
  air = severity * {'clear': 0.0, 'haze': 0.48, 'rain': 0.16}[weather]
  result = cv2.convertScaleAbs(image, alpha=exposure * (1 - air), beta=air * 185.0)
  if weather == 'rain':
    # Frame-indexed generator maintains pairing even when camera detection is decimated.
    rng = np.random.default_rng([spec.seed, frame, int(role)])
    area = int(severity * w * h / 430)
    mask = np.zeros((h, w), np.uint8)
    xy = rng.integers([0, 0], [w, h], size=(area, 2), dtype=np.int32)
    if len(xy):
      cv2.polylines(
        mask, list(np.stack([xy, xy + np.array([-max(1, h // 100), max(3, h // 24)], np.int32)], axis=1)), False, 45, 1, cv2.LINE_AA
      )
    result = cv2.add(result, cv2.cvtColor(mask, cv2.COLOR_GRAY2RGB))
  return result


class FixedRig:
  def __init__(self, spec, *, size=(512, 256), ring=True, perception=None, stride=4):
    require(ring or perception is None, 'image tracking requires seven cameras')
    require(isinstance(stride, int) and 1 <= stride <= 10, 'invalid perception period')
    self.spec, self.size, self.stride = spec, size, stride
    self.roles = tuple(MOUNTS) if ring else (View.FRONT,)
    self.perception = perception
    self.rgb, self.cameras = {}, {}

  def configure(self, cfg):
    cfg['sensors'] = {sensor_name(role): (RGBCamera, *self.size) for role in self.roles}
    cfg['vehicle_config']['image_source'] = 'rgb_wide'

  def mount(self, engine, ego):
    self.cameras = {}
    self.rgb = {}
    self.captures = {role: 0 for role in self.roles}
    self.exposures = 0
    self.last_step = -1
    self._sensors = {}
    for role in self.roles:
      sensor = engine.sensors[sensor_name(role)]
      yaw, pitch, hfov, x, y = MOUNTS[role]
      sensor.get_lens().setFov(hfov)
      sensor.track(ego.origin, (-y, x, 1.22), (yaw, pitch, 0.0))
      self._sensors[role] = sensor
      # A fixed calibrated height. Do not query target actor locations or depth buffers.
      self.cameras[role] = calibration(role, self.size, float(ego.HEIGHT) / 2 + 1.22, tuple(sensor.get_lens().getFov()))
    engine.graphicsEngine.renderFrame()
    engine.graphicsEngine.renderFrame()
    if self.perception is not None:
      self.perception.reset(self.cameras)

  def capture(self, step):
    require(step == self.last_step + 1, 'non-sequential camera tick')
    self.last_step = step
    active = step % self.stride == 0
    self.rgb = {}
    for role in self.roles if active else (View.FRONT,):
      bgr = self._sensors[role].get_rgb_array_cpu()
      require(bgr.shape == (self.size[1], self.size[0], 3) and bgr.dtype == np.uint8, 'unexpected camera output')
      rgb = np.ascontiguousarray(bgr[..., ::-1])
      self.rgb[role] = stress_rgb(rgb, self.spec, step, role)
      self.captures[role] += 1
    if active:
      self.exposures += 1
    return self.rgb[View.FRONT]

  def track(self, ts, pos, heading, speed):
    require(self.perception is not None, 'no perception instance')
    return self.perception.step(ts, pos, heading, speed, self.rgb if len(self.rgb) == 7 else None)
