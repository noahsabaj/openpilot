"""Closed-loop 20 Hz benchmark runner and side-by-side Front + 360° BEV MP4 exporter."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
import time

import cv2
import numpy as np

from .metrics import render_markdown, summarize_results
from .policies import make_policy
from .scenarios import ScenarioSpec, UrbanWorldWrapper, build_eval25


def _render_bev_panel(obs: dict, action, size: int = 384) -> np.ndarray:
  """Render a crisp 20 Hz 360° BEV radar HUD panel matching Drive-Lab aesthetics."""
  img = np.full((size, size, 3), (12, 18, 22), dtype=np.uint8)
  cx, cy = size // 2, int(size * 0.62)
  ppm = size / 56.0  # 56 m span (-20..+36 m forward)

  def to_px(x_fwd: float, y_left: float) -> tuple[int, int]:
    return int(round(cx - y_left * ppm)), int(round(cy - x_fwd * ppm))

  # Range rings (10 m, 20 m, 30 m)
  for m in (10, 20, 30):
    cv2.circle(img, (cx, cy), int(m * ppm), (44, 62, 70), 1, cv2.LINE_AA)
    cv2.putText(img, f'{m}m', (cx + 4, cy - int(m * ppm) + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (110, 140, 150), 1, cv2.LINE_AA)

  # Route centerline ahead
  route = obs['route']
  px_h = obs['heading']
  ch, sh = math.cos(px_h), math.sin(px_h)
  pts = []
  for rx, ry, _ in route:
    dx, dy = float(rx) - obs['pos'][0], float(ry) - obs['pos'][1]
    ex, ey = ch * dx + sh * dy, -sh * dx + ch * dy
    if -10.0 <= ex <= 38.0 and abs(ey) <= 28.0:
      pts.append(to_px(ex, ey))
  if len(pts) >= 2:
    cv2.polylines(img, [np.asarray(pts, dtype=np.int32)], False, (95, 190, 175), 2, cv2.LINE_AA)

  # Stop line bar if ahead
  sd = obs['stop_line_dist_m']
  if sd is not None and -5.0 <= sd <= 35.0:
    p1, p2 = to_px(sd, -4.0), to_px(sd, 4.0)
    col = (40, 60, 240) if obs['traffic_light_state'] == 'red' else ((40, 200, 245) if obs['traffic_light_state'] == 'yellow' else (180, 200, 200))
    cv2.line(img, p1, p2, col, 3, cv2.LINE_AA)

  # Ego footprint
  e_pts = np.asarray([to_px(2.4, 0.95), to_px(2.4, -0.95), to_px(-2.1, -0.95), to_px(-2.1, 0.95)], dtype=np.int32)
  cv2.fillPoly(img, [e_pts], (180, 238, 120))

  # Confirmed BEV tracks + alert rings
  alert_ids = {a['track_id'] for a in obs['bev_alerts']}
  for tr in obs['bev_tracks']:
    if not tr.confirmed:
      continue
    px, py = to_px(tr.x, tr.y)
    if not (0 <= px < size and 0 <= py < size):
      continue
    if tr.track_id in alert_ids:
      cv2.circle(img, (px, py), 11, (90, 110, 255), 2, cv2.LINE_AA)
    cv2.circle(img, (px, py), 6, (214, 246, 101) if tr.tag == 'vehicle' else (128, 204, 255), -1, cv2.LINE_AA)
    cv2.putText(img, f'T{tr.track_id}', (px + 8, py + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (235, 248, 248), 1, cv2.LINE_AA)

  # HUD footer
  light_txt = obs['traffic_light_state'].upper()
  reason = action.debug.get('reason', '')
  cv2.rectangle(img, (0, size - 44), (size, size), (8, 14, 18), -1)
  cv2.putText(
    img,
    f"v={obs['speed']:.1f}m/s  a={action.accel_mps2:+.2f}  L={light_txt}  D={obs['desire_id']}",
    (10, size - 25),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.42,
    (220, 245, 240),
    1,
    cv2.LINE_AA,
  )
  n_conf = sum(t.confirmed for t in obs['bev_tracks'])
  cv2.putText(img, f'BEV tracks={n_conf}  {reason}', (10, size - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (130, 225, 200), 1, cv2.LINE_AA)
  return img


def _compose_frame(obs: dict, action, title: str) -> np.ndarray:
  # Front narrow RGB (256x512 -> 384x768) + BEV (384x384) side by side (total 384x1152).
  road_bgr = cv2.cvtColor(obs['rgb_road'], cv2.COLOR_RGB2BGR)
  road_big = cv2.resize(road_bgr, (768, 384), interpolation=cv2.INTER_LINEAR)
  cv2.rectangle(road_big, (0, 0), (768, 30), (10, 16, 20), -1)
  cv2.putText(road_big, title, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (225, 248, 245), 1, cv2.LINE_AA)
  bev_bgr = _render_bev_panel(obs, action, size=384)
  return np.hstack([road_big, bev_bgr])


def _write_mp4_h264(frames_bgr: list[np.ndarray], out_path: Path, fps: int = 20) -> None:
  out_path.parent.mkdir(parents=True, exist_ok=True)
  h, w = frames_bgr[0].shape[:2]
  ffmpeg = shutil.which('ffmpeg')
  if ffmpeg is not None:
    cmd = [
      ffmpeg,
      '-y',
      '-f',
      'rawvideo',
      '-vcodec',
      'rawvideo',
      '-pix_fmt',
      'bgr24',
      '-s',
      f'{w}x{h}',
      '-r',
      str(fps),
      '-i',
      '-',
      '-c:v',
      'libx264',
      '-pix_fmt',
      'yuv420p',
      '-movflags',
      '+faststart',
      '-crf',
      '23',
      str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    assert proc.stdin is not None
    for f in frames_bgr:
      proc.stdin.write(f.tobytes())
    proc.stdin.close()
    proc.wait(timeout=120)
    if proc.returncode == 0:
      return
  fourcc = cv2.VideoWriter_fourcc(*'mp4v')
  vw = cv2.VideoWriter(str(out_path), fourcc, float(fps), (w, h))
  for f in frames_bgr:
    vw.write(f)
  vw.release()


def run_episode(policy, spec: ScenarioSpec, *, record_frames: bool = False) -> tuple[dict, list[np.ndarray]]:
  render_rgb = record_frames or (policy.name != 'oracle')
  world = UrbanWorldWrapper(spec, render_rgb=render_rgb)
  frames: list[np.ndarray] = []
  lat_accels: list[float] = []
  accels: list[float] = []
  step_ms: list[float] = []
  try:
    obs = world.reset()
    policy.reset(spec)
    done = False
    while not done:
      t0 = time.perf_counter()
      act = policy.step(obs)
      step_ms.append((time.perf_counter() - t0) * 1000.0)
      accels.append(act.accel_mps2)
      lat_accels.append(obs['speed'] * obs['speed'] * act.curvature_left_rad_m)
      if record_frames:
        frames.append(_compose_frame(obs, act, f'{policy.name} | {spec.scenario_id} ({spec.family}) | t={obs["t_s"]:.1f}s'))
      obs, done = world.step(act.steer_norm, act.throttle_brake)
  finally:
    world.close()

  comp = float(np.clip(100.0 * world.prev_s / max(1.0, world.goal_s), 0.0, 100.0))
  timeout = not world.arrived and not world.violations['collision'] and not world.violations['off_road']
  full_pass = world.arrived and not any(world.violations.values())
  lat_jerk = np.diff(lat_accels) / 0.05 if len(lat_accels) >= 2 else np.zeros(1)
  ep = {
    'policy': policy.name,
    'scenario_id': spec.scenario_id,
    'family': spec.family,
    'seed': spec.seed,
    'arrived': bool(world.arrived),
    'full_pass': bool(full_pass),
    'route_completion_pct': round(comp, 1),
    'collision': bool(world.violations['collision']),
    'red_light_run': bool(world.violations['red_light_run']),
    'stop_sign_miss': bool(world.violations['stop_sign_miss']),
    'off_road': bool(world.violations['off_road']),
    'timeout': bool(timeout),
    'steps': int(world.step_idx),
    'rms_lat_jerk': round(float(np.sqrt(np.mean(lat_jerk * lat_jerk))), 2),
    'min_accel_mps2': round(float(min(accels)) if accels else 0.0, 2),
    'mean_step_ms': round(float(np.mean(step_ms)) if step_ms else 0.0, 2),
  }
  return ep, frames


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument('--suite', default='eval25')
  p.add_argument('--policies', default='oracle,stock_scarab,hybrid_v1')
  p.add_argument('--out', type=Path, required=True)
  p.add_argument('--record-demo', type=Path, default=None)
  p.add_argument('--headless', action='store_true')
  args = p.parse_args()

  specs = build_eval25()
  policy_names = [x.strip() for x in args.policies.split(',') if x.strip()]
  episodes: list[dict] = []
  demo_frames: list[np.ndarray] = []

  for pname in policy_names:
    pol = make_policy(pname)
    t_pol = time.monotonic()
    for sp in specs:
      rec = args.record_demo is not None and pname == 'hybrid_v1' and sp.scenario_id in ('L00', 'T00')
      ep, fr = run_episode(pol, sp, record_frames=rec)
      episodes.append(ep)
      if rec and fr:
        demo_frames.extend(fr)
      print(
        f"[{pname:12s}] {sp.scenario_id} ({sp.family:19s}) | pass={int(ep['full_pass'])} comp={ep['route_completion_pct']:5.1f}% " +
        f"col={int(ep['collision'])} red={int(ep['red_light_run'])} stp={int(ep['stop_sign_miss'])} off={int(ep['off_road'])} t={ep['steps']*0.05:4.1f}s",
        flush=True,
      )
    print(f'Finished policy {pname} in {time.monotonic() - t_pol:.1f}s', flush=True)

  summary = summarize_results(episodes)
  args.out.mkdir(parents=True, exist_ok=True)
  (args.out / 'closed-loop-report.json').write_text(json.dumps(summary, indent=2) + '\n')
  (args.out / 'closed-loop-report.md').write_text(render_markdown(summary))
  if args.record_demo is not None and demo_frames:
    _write_mp4_h264(demo_frames, args.record_demo, fps=20)
    print(f'Wrote demo video {args.record_demo} ({len(demo_frames)} frames)', flush=True)
  print(f"Wrote {args.out / 'closed-loop-report.json'} and .md", flush=True)


if __name__ == '__main__':
  main()
