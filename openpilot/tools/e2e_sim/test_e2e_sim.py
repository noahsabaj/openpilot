"""Image packing, simulated tracks, video export and one short rendered drive."""

from __future__ import annotations

import math

import cv2
import numpy as np
from PIL import Image
import pytest

from openpilot.tools.e2e_sim.camera_rig import SimBEVBridge, extract_upper_fov_rgb, rgb_to_openpilot_yuv6
from openpilot.tools.e2e_sim.challenge import ChallengeSpec, ChallengeWorld
from openpilot.tools.e2e_sim.policies import _curvature_to_steer_norm, make_policy
from openpilot.tools.e2e_sim.runner import _write_mp4_h264
from openpilot.tools.e2e_sim.scenarios import LIGHT_COLORS
from openpilot.tools.e2e_sim.sensors import FixedRig


def _yuv6_to_rgb(p: np.ndarray) -> np.ndarray:
  y = np.empty((256, 512), np.uint8)
  for q in range(4):
    y[q % 2 :: 2, q // 2 :: 2] = p[q]
  uv = p[4:].repeat(2, axis=1).repeat(2, axis=2)
  return np.asarray(Image.fromarray(np.dstack((y, uv[0], uv[1])), mode='YCbCr').convert('RGB'), dtype=np.uint8)


def test_yuv6_roundtrip_and_upper_fov():
  rng = np.random.default_rng(7)
  grad_x = np.linspace(0, 255, 512, dtype=np.float32)[None, :, None]
  grad_y = np.linspace(0, 255, 256, dtype=np.float32)[:, None, None]
  base_rgb = np.dstack([grad_x.repeat(256, 0), grad_y.repeat(512, 1), np.full((256, 512, 1), 120.0)])
  img = np.clip(base_rgb + rng.integers(-2, 3, (256, 512, 3)), 0, 255).astype(np.uint8)
  yuv = rgb_to_openpilot_yuv6(img)
  assert yuv.shape == (6, 128, 256) and yuv.dtype == np.uint8
  rec = _yuv6_to_rgb(yuv)
  mae = float(np.mean(np.abs(rec.astype(np.float32) - img.astype(np.float32))))
  assert mae < 3.0, f'YCbCr roundtrip MAE too high: {mae}'
  up = extract_upper_fov_rgb(img)
  assert up.shape == (96, 256, 3) and up.dtype == np.uint8


def test_steering_sign():
  assert _curvature_to_steer_norm(+0.05) > 0.0
  assert _curvature_to_steer_norm(-0.05) < 0.0


def test_sim_bev_tracker_wiring():
  bridge = SimBEVBridge(noise_std_m=0.0, seed=0)
  for k in range(4):
    tracks, alerts = bridge.step(k * 50_000_000, (0.0, 0.0), 0.0, 10.0, [{'x': 15.0, 'y': 0.2, 'tag': 'vehicle'}], plan_xy=[[10.0, 0.0], [20.0, 0.0]])
  confirmed = [t for t in tracks if t.confirmed]
  assert len(confirmed) == 1 and math.isclose(confirmed[0].x, 15.0, abs_tol=0.5)
  assert any(a['kind'] == 'front_conflict' for a in alerts)


def test_rendered_drive_shows_the_light():
  spec = ChallengeSpec('smoke', 'signal_intersection', 205, 'SXS', 0.0, 11.0, light='red', light_tail_s=5.0)
  rig = FixedRig(spec, ring=False)
  rig.pair_yuv6 = 'what the rig made'
  world, driver = ChallengeWorld(spec, rig), make_policy('oracle')
  try:
    obs = world.reset()
    driver.reset(spec)
    assert obs['rgb_wide'].shape == (256, 512, 3) and obs['upper_rgb'].shape == (96, 256, 3)
    assert obs['pair_yuv6'] == 'what the rig made'
    while obs['stop_line_dist_m'] > 12.0:
      act = driver.step(obs)
      obs, _ = world.step(act.steer_norm, act.throttle_brake)
    assert obs['speed'] > 1.0 and obs['traffic_light_state'] == 'red'
    lit = np.abs(obs['rgb_wide'][:128].astype(int) - 255 * np.array(LIGHT_COLORS['red'][:3])).max(axis=2) < 80
    assert lit.sum() > 25
  finally:
    world.close()


def test_video_falls_back_to_opencv(tmp_path, monkeypatch, capsys):
  tool = tmp_path / 'ffmpeg'
  tool.write_text('#!/bin/sh\necho no encoder >&2\nexit 1\n')
  tool.chmod(0o755)
  monkeypatch.setenv('PATH', f'{tmp_path}:/usr/bin:/bin')
  frames = [np.full((256, 512, 3), 8 * k, np.uint8) for k in range(20)]
  out = tmp_path / 'clip.mp4'
  _write_mp4_h264(frames, out)
  assert 'no encoder' in capsys.readouterr().out
  assert int(cv2.VideoCapture(str(out)).get(cv2.CAP_PROP_FRAME_COUNT)) == 20
  (tmp_path / 'folder.mp4').mkdir()
  with pytest.raises(RuntimeError, match='could not encode'):
    _write_mp4_h264(frames, tmp_path / 'folder.mp4')
