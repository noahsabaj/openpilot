"""Fast headless unit tests for `openpilot.tools.e2e_sim`."""

from __future__ import annotations

import math

import cv2
import numpy as np
from PIL import Image
import pytest

from openpilot.tools.e2e_sim.camera_rig import SimBEVBridge, detect_signal_color_from_rgb, extract_upper_fov_rgb, rgb_to_openpilot_yuv6
from openpilot.tools.e2e_sim.metrics import render_markdown, summarize_results
from openpilot.tools.e2e_sim.policies import _curvature_to_steer_norm, encode_bev_tokens, make_policy
from openpilot.tools.e2e_sim.runner import _write_mp4_h264
from openpilot.tools.e2e_sim.scenarios import (
  DESIRE_NONE,
  DESIRE_TURN_LEFT,
  DESIRE_TURN_RIGHT,
  ScenarioSpec,
  UrbanWorldWrapper,
  build_eval25,
  build_train_specs,
)
from openpilot.tools.surround_lab.bev import EgoTrack
from openpilot.tools.surround_lab.rig import View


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


def test_steering_sign_and_disjoint_seeds():
  assert _curvature_to_steer_norm(+0.05) > 0.0
  assert _curvature_to_steer_norm(-0.05) < 0.0
  eval_seeds = {s.seed for s in build_eval25()}
  train_seeds = {s.seed for s in build_train_specs(n_per_family=4)}
  assert len(eval_seeds) == 25
  assert eval_seeds.isdisjoint(train_seeds)


def test_sim_bev_tracker_wiring():
  bridge = SimBEVBridge(noise_std_m=0.0, seed=0)
  for k in range(4):
    tracks, alerts = bridge.step(k * 50_000_000, (0.0, 0.0), 0.0, 10.0, [{'x': 15.0, 'y': 0.2, 'tag': 'vehicle'}], plan_xy=[[10.0, 0.0], [20.0, 0.0]])
  confirmed = [t for t in tracks if t.confirmed]
  assert len(confirmed) == 1 and math.isclose(confirmed[0].x, 15.0, abs_tol=0.5)
  assert any(a['kind'] == 'front_conflict' for a in alerts)


def test_closed_loop_smoke_oracle():
  spec = ScenarioSpec('smokeT', 'urban_route_turns', 215, 'SXS', traffic_density=0.0, target_speed_mps=10.0, max_steps=60, turn_cmd='left')
  world = UrbanWorldWrapper(spec)
  pol = make_policy('oracle')
  try:
    obs = world.reset()
    pol.reset(spec)
    assert obs['rgb_road'].shape == (256, 512, 3) and obs['pair_yuv6'].shape == (2, 6, 128, 256)
    for _ in range(40):
      act = pol.step(obs)
      obs, done = world.step(act.steer_norm, act.throttle_brake)
      if done:
        break
    assert obs['speed'] > 1.0
  finally:
    world.close()


NO_LEFT_BRANCH = pytest.mark.xfail(strict=True, raises=AssertionError, reason='the T04 map has no left branch')


@pytest.mark.parametrize(
  'spec',
  [pytest.param(s, id=s.scenario_id, marks=NO_LEFT_BRANCH if s.scenario_id == 'T04' else ()) for s in build_eval25() if s.family == 'urban_route_turns'],
)
def test_turn_desire_and_final_heading(spec):
  desire, turn = {'left': (DESIRE_TURN_LEFT, 90.0), 'right': (DESIRE_TURN_RIGHT, -90.0)}[spec.turn_cmd]
  world = UrbanWorldWrapper(spec, render_rgb=False)
  pol = make_policy('oracle')
  try:
    obs = world.reset()
    pol.reset(spec)
    start, desires, done = obs['heading'], set(), False
    while not done:
      act = pol.step(obs)
      obs, done = world.step(act.steer_norm, act.throttle_brake)
      desires.add(obs['desire_id'])
    assert world.arrived and desires == {DESIRE_NONE, desire}
    assert abs(math.degrees(obs['heading'] - start) - turn) < 15.0
  finally:
    world.close()


def test_red_light_violation_flag():
  spec = ScenarioSpec('smokeL', 'signal_intersection', 205, 'SXS', traffic_density=0.0, target_speed_mps=14.0, max_steps=200, red_duration_s=15.0)
  world = UrbanWorldWrapper(spec)
  try:
    obs = world.reset()
    assert obs['traffic_light_state'] == 'red'
    for _ in range(180):
      obs, done = world.step(0.0, 1.0)
      if world.violations['red_light_run'] or done:
        break
    assert world.violations['red_light_run'], 'Expected red-light violation when flooring through red light'
  finally:
    world.close()


def test_scarab_policy_decodes_real_plan_and_hidden():
  pol = make_policy('stock_scarab')
  spec = build_eval25()[0]
  pol.reset(spec)
  grad = np.tile(np.linspace(0, 255, 256, dtype=np.uint8), (128, 1))
  pair = np.stack([np.stack([grad] * 6, axis=0), np.stack([grad] * 6, axis=0)], axis=0)
  obs = {'pair_yuv6': pair, 'desire_id': 0, 'speed': 10.0, 'target_speed_mps': 12.0}
  for _ in range(2):
    act = pol.step(obs)
    assert math.isfinite(act.curvature_left_rad_m) and math.isfinite(act.accel_mps2)
  assert pol.last_hidden.shape == (512,)
  assert float(np.linalg.norm(pol.last_hidden)) > 0.0


def test_beacon_visible_in_rgb():
  spec = ScenarioSpec('smokeBeacon', 'signal_intersection', 205, 'SXS', traffic_density=0.0, target_speed_mps=11.0, max_steps=60, red_duration_s=15.0)
  world = UrbanWorldWrapper(spec)
  pol = make_policy('oracle')
  try:
    obs = world.reset()
    pol.reset(spec)
    best_red = 0.0
    for _ in range(35):
      sc = detect_signal_color_from_rgb(obs['rgb_road'], obs['rgb_wide'])
      best_red = max(best_red, sc['red'])
      act = pol.step(obs)
      obs, done = world.step(act.steer_norm, act.throttle_brake)
      if done:
        break
    assert best_red >= 25.0, f'Expected bright red beacon pixels >= 25.0, got {best_red:.1f}'
  finally:
    world.close()


def test_encode_bev_tokens_corridor_and_closing():
  lead = EgoTrack(1, 'vehicle', 10.0, 0.2, 6.0, 0.0, 10.002, 0.0, 0.95, 6, 0, True, (View.FRONT,))
  adj = EgoTrack(2, 'vehicle', 10.0, -3.8, 6.0, 0.0, 10.698, 20.8, 0.95, 6, 0, True, (View.FRONT_RIGHT,))
  toks, msk = encode_bev_tokens([adj, lead], max_k=12, ego_speed=13.0)
  assert msk[0] and msk[1] and not msk[2]
  # Nearest track is `lead` (range 10.002 < 10.698)
  assert toks[0, 5] == 1.0
  assert toks[1, 5] == 0.0
  assert math.isclose(float(toks[0, 6]), (13.0 - 6.0) / 15.0, rel_tol=1e-4)
  assert math.isclose(float(toks[0, 7]), (13.0 - 6.0) / 10.0, rel_tol=1e-4)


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


def test_report_describes_the_suite_it_was_given():
  flags = dict.fromkeys(('collision', 'red_light_run', 'stop_sign_miss', 'off_road', 'timeout'), False)
  rest = dict(flags, route_completion_pct=90.0, rms_lat_jerk=1.0, mean_step_ms=2.0)
  episodes = [
    dict(rest, policy=p, scenario_id=s, family=f, full_pass=s == 'T04' or p == 'oracle')
    for p in ('oracle', 'stock_scarab')
    for s, f in (('T00', 'urban_route_turns'), ('T04', 'urban_route_turns'), ('H00', 'highway_curve'))
  ]
  text = render_markdown(summarize_results(episodes))
  assert '3 development scenarios in 2 families' in text and '(`n=3` scenarios' in text
  assert 'Apple' not in text
  assert text.count('| `stock_scarab` (invalid) |') == 3 and '`oracle` (invalid)' not in text
  assert 'T04 is not a turn' in text and '`oracle` 1/1, `stock_scarab` 0/1.' in text
  plain = render_markdown(summarize_results([e for e in episodes if e['policy'] == 'oracle' and e['scenario_id'] == 'H00']))
  assert 'invalid' not in plain and 'T04' not in plain
