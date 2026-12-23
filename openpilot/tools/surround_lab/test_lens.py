"""Wide-angle projection limits and exact lens inversion."""

from dataclasses import asdict
import json

import numpy as np
import pytest

from .lens import Camera, load_rig, undistort
from .rig import View
from .test_surround import fixture


def lens_camera(lens, coeffs, focal, yaw=0.0):
  base = fixture(View.FRONT, yaw)
  K = np.array([[focal, 0.0, 640.0], [0.0, focal, 480.0], [0.0, 0.0, 1.0]])
  return Camera(View.FRONT, 1280, 960, K, base.vehicle_from_camera, base.center, lens, coeffs)


def horizon(angles):
  a = np.radians(angles)
  return np.stack((np.cos(a), -np.sin(a), np.zeros_like(a)), axis=-1)


def test_rays_past_the_brown_turning_point_are_not_folded_back():
  cam = lens_camera('brown', (-0.3, 0.0, 0.0, 0.0, 0.0), 600.0)
  x, _, ok = cam.project(horizon([0.0, 20.0, 40.0, 46.0, 50.0, 58.0, 60.0, 61.0, 62.0, 63.0]), parallel=True)
  assert ok.tolist() == [True] * 4 + [False] * 6
  assert np.all(np.diff(x[:4]) > 0) and np.all(x[4:] == -1)
  # Ordinary lenses are unchanged.
  for args in [('pinhole', (), 600.0), ('brown', (0.05, 0.01, 0.0, 0.0, 0.0), 600.0), ('fisheye', (0.05, -0.01, 0.0, 0.0), 380.0)]:
    cam = lens_camera(*args)
    rays = horizon(np.linspace(-89, 89, 300))
    for a, b in zip(cam.project(rays, parallel=True), super(Camera, cam).project(rays, parallel=True), strict=True):
      np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize(
  'lens,coeffs,focal,widest',
  [
    ('fisheye', (0.0, 0.0, 0.0, 0.0), 380.0, 85),
    ('fisheye', (0.05, -0.01, 0.0, 0.0), 380.0, 85),
    ('fisheye', (-0.03, 0.004, -0.002, 0.0002), 380.0, 85),
    ('brown', (-0.3, 0.0, 0.0, 0.0, 0.0), 600.0, 45),
    ('brown', (-0.35, 0.15, 0.0005, 0.0003, -0.03), 500.0, 55),
    ('brown', (0.1, 0.05, 0.002, 0.001, 0.02), 500.0, 40),
    ('brown', (0.05166, 0.09329, 0.00095, -0.000175, -0.03088), 300.0, 55),
  ],
)
def test_undistort_inverts_project(lens, coeffs, focal, widest):
  cam = lens_camera(lens, coeffs, focal)
  off = np.radians(np.arange(0, widest + 1, 5, dtype=float))
  for around in np.radians([0.0, 60.0, 135.0, 270.0]):
    rays = np.stack((np.cos(off), np.sin(off) * np.cos(around), np.sin(off) * np.sin(around)), axis=-1)
    xs, ys, ok = cam.project(rays, parallel=True)
    assert ok[:4].all()
    for ray, x, y in zip(rays[ok], xs[ok], ys[ok], strict=True):
      back = cam.vehicle_from_camera @ np.array([*undistort(cam, x, y), 1.0])
      assert np.linalg.norm(np.cross(back / np.linalg.norm(back), ray)) < 1e-3


def test_ground_point_through_a_wide_fisheye():
  # 4 m to the side at 1 m height. The frozen inversion in bev.py returns 1.17 m forward at 80 degrees.
  cam = lens_camera('fisheye', (0.0, 0.0, 0.0, 0.0), 380.0)
  for degrees in (65.0, 75.0, 80.0):
    forward = float(np.sqrt(16.0 + cam.center[2] ** 2) / np.tan(np.radians(degrees)))
    (x,), (y,), ok = cam.project(np.array([[forward, 4.0, 0.0]]))
    assert ok[0]
    ray = cam.vehicle_from_camera @ np.array([*undistort(cam, x, y), 1.0])
    point = cam.center - ray * cam.center[2] / ray[2]
    np.testing.assert_allclose(point, [forward, 4.0, 0.0], atol=2e-3)


def test_pixels_without_a_ray():
  assert undistort(lens_camera('fisheye', (0.0, 0.0, 0.0, 0.0), 300.0), 640.0 + 300.0 * 1.6, 480.0) is None
  assert undistort(lens_camera('brown', (-0.3, 0.0, 0.0, 0.0, 0.0), 600.0), 640.0 + 600.0 * 0.72, 480.0) is None


def test_load_rig_keeps_the_calibration(tmp_path):
  spec = asdict(lens_camera('brown', (-0.3, 0.0, 0.0, 0.0, 0.0), 600.0))
  spec['role'] = spec.pop('view').name
  path = tmp_path / 'rig.json'
  text = json.dumps({'coordinate_system': 'forward-left-up', 'time_unit': 'ns', 'cameras': [spec]}, default=np.ndarray.tolist)
  path.write_text(text)
  cam = load_rig(path)[View.FRONT]
  assert isinstance(cam, Camera) and cam.coeffs == (-0.3, 0.0, 0.0, 0.0, 0.0)
  assert not cam.project(horizon([60.0]), parallel=True)[2].any()
