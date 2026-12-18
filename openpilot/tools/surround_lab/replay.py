"""Recorded image folders -> private native VisionIPC channels -> calibrated preview.

Reads timestamped local JPEG/PNG frames only. The lab never publishes production
camera service names, messages or vehicle commands. A missing stream leaves a hole.
"""

from __future__ import annotations
import argparse
import json
import subprocess
import time
from pathlib import Path
import numpy as np
import cv2
from .rig import Alignment, Projector, View, directions, ground, load_rig, require
from .transport import ReplayBus, Receiver, to_nv12, from_nv12

WIDTH, HEIGHT = 3072, 1168
NAMES = [View.FRONT_LEFT, View.LEFT, View.REAR_LEFT, View.FRONT_RIGHT, View.RIGHT, View.REAR_RIGHT]
SLOTS = {View.FRONT: (800, 320, 582, 768)}
SLOTS.update({r: (1392 + (i % 3) * 560, 320 + (i // 3) * 424, 560, 424) for i, r in enumerate(NAMES)})


def camera_files(root, spec):
  folder = (root / spec['directory']).resolve()
  require(folder.is_relative_to(root.resolve()), 'camera directory outside recording root')
  table = {}
  for p in folder.iterdir():
    if p.suffix.lower() not in ('.jpg', '.png', '.jpeg'):
      continue
    require(p.is_file() and p.resolve().is_relative_to(root.resolve()) and p.stem.isdigit(), 'expect local capture-time filenames')
    t = int(p.stem)
    require(t not in table, 'duplicate timestamp')
    table[t] = p
  return table


def read_image(path, cam, original_size):
  im = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
  require(im is not None and im.shape[1::-1] == tuple(original_size), 'bad source image size')
  return cv2.resize(im, (cam.width, cam.height), interpolation=cv2.INTER_AREA)


def encode(path, fps, width, height):
  return subprocess.Popen(
    [
      'ffmpeg',
      '-y',
      '-loglevel',
      'error',
      '-f',
      'rawvideo',
      '-pix_fmt',
      'bgr24',
      '-framerate',
      str(fps),
      '-s',
      f'{width}x{height}',
      '-i',
      '-',
      '-an',
      '-map_metadata',
      '-1',
      '-c:v',
      'libx264',
      '-pix_fmt',
      'yuv420p',
      '-crf',
      '17',
      '-g',
      '12',
      '-threads',
      '4',
      '-preset',
      'veryfast',
      '-movflags',
      '+faststart',
      str(path),
    ],
    stdin=subprocess.PIPE,
  )


def replay(manifest, root, output, anchor=View.FRONT, start=0, count=220, fps=20, margin_ms=25.0, layout='atlas'):
  cv2.setNumThreads(1)
  cams = load_rig(manifest)
  specs = {View[x['role']]: x for x in json.loads(manifest.read_text())['cameras']}
  files = {k: camera_files(root, specs[k]) for k in cams}
  require(anchor in cams and files[anchor], 'empty reference camera')
  require(0 <= margin_ms <= 100 and 0 < fps <= 120 and start >= 0 and count > 0, 'invalid timing')
  ts = {k: sorted(x) for k, x in files.items()}
  timeline = ts[anchor][start : start + count]
  require(len(timeline) == count, 'incomplete reference timeline')
  require(count == 1 or np.max(np.abs(np.diff(timeline) * 1e-9 - 1 / fps)) < 0.25 / fps, 'reference cadence differs from playback rate')
  match = Alignment(ts, int(margin_ms * 1e6))
  proj = Projector(cams, directions(WIDTH, 320), parallel=True)
  bird = Projector(cams, ground(800, 0.03))
  output.mkdir(exist_ok=True, parents=True)
  # The atlas suits the AV2 example. The generic layout also supports bumper and rear-center.
  if layout == 'atlas':
    require(set(cams) == set(SLOTS), 'use general layout for a different rig')
    slots = SLOTS
  else:
    slots = {key: (816 + 750 * (i % 3), 320 + 282 * (i // 3), 750, 282) for i, key in enumerate(sorted(cams))}
  bus = ReplayBus(cams)
  listener = Receiver(bus.name, cams)
  from msgq.visionipc import VisionIpcClient

  require(VisionIpcClient.available_streams(bus.name, False) == set(map(int, cams)), 'stream discovery mismatch')
  metadata = {
    'fps': fps,
    'start': start,
    'first_reference_ns': int(timeline[0]),
    'timestamp_tolerance_ms': margin_ms,
    'anchor': anchor.name,
    'slots': {k.name: v for k, v in slots.items()},
    'ids': {k.name: int(k) for k in cams},
    'horizon_deg_by_role': {},
    'frames': [],
  }
  for k in cams:
    metadata['horizon_deg_by_role'][k.name] = round(360 * proj.valid[k][160].mean(), 3)
  channels = 0
  started = time.monotonic()
  with encode(output / 'surround.mp4', fps, WIDTH, HEIGHT) as encoder:
    for i, ref in enumerate(timeline):
      take = match.at(ref)
      decoded = {}
      offsets = {}
      canvas = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
      canvas[:] = [26, 22, 18]
      for k, (source_id, t) in take.items():
        c = cams[k]
        im = read_image(files[k][t], c, specs[k].get('source_size', [c.width, c.height]))
        data = to_nv12(im)
        crc = bus.publish(k, source_id, t, data)
        raw = listener.receive(k, source_id, t, crc)
        require(data == raw, 'payload round trip mismatch')
        decoded[k] = from_nv12(raw, c.width, c.height)
        offsets[k.name] = round((t - ref) * 1e-6, 6)
        channels += 1
        x, y, w, h = slots[k]
        if layout == 'general':
          scale = min(w / c.width, h / c.height)
          rw, rh = round(c.width * scale), round(c.height * scale)
          x += (w - rw) // 2
          y += (h - rh) // 2
          w, h = rw, rh
        canvas[y : y + h, x : x + w] = cv2.resize(decoded[k], (w, h), interpolation=cv2.INTER_AREA)
      pano, visible = proj.render(decoded)
      top, groundmask = bird.render(decoded)
      canvas[:320] = pano
      canvas[320:1120, :800] = top
      metadata['frames'].append(
        {
          'index': i,
          'relative_ms': round((ref - timeline[0]) / 1e6, 6),
          'skew_ms': offsets,
          'span_ms': round(max(offsets.values()) - min(offsets.values()), 6),
          'horizon_deg': round(360.0 * visible[160].mean(), 3),
          'ground_visible': round(float(groundmask.mean()), 6),
          'missing': [k.name for k in cams if k not in decoded],
        }
      )
      if i == 0:
        cv2.imwrite(str(output / 'sample.jpg'), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 93])
        for absent in cams:
          rest = {k: v for k, v in decoded.items() if k != absent}
          _, partial = proj.render(rest)
          metadata.setdefault('single_stream_drop', {})[absent.name] = round(360 * float(partial[160].mean()), 3)
      encoder.stdin.write(canvas.tobytes())
      if not (i + 1) % 40:
        print(i + 1, 'groups', channels, 'verified channel frames', flush=True)
    encoder.stdin.close()
    require(encoder.wait() == 0, 'video encode failed')
  metadata['verified_payloads'] = channels
  metadata['elapsed_seconds'] = round(time.monotonic() - started, 3)
  (output / 'alignment.json').write_text(json.dumps(metadata, indent=2) + '\n')
  print(
    'Verified',
    channels,
    'NV12 frames',
    'min horizon coverage',
    min(x['horizon_deg'] for x in metadata['frames']),
    'max exposure timestamp span (ms)',
    max(x['span_ms'] for x in metadata['frames']),
    flush=True,
  )


if __name__ == '__main__':
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument('manifest', type=Path)
  p.add_argument('root', type=Path)
  p.add_argument('output', type=Path)
  p.add_argument('--anchor', choices=[k.name for k in View], default='FRONT')
  p.add_argument('--start', type=int, default=0)
  p.add_argument('--count', type=int, default=220)
  p.add_argument('--fps', type=float, default=20)
  p.add_argument('--margin-ms', type=float, default=25)
  p.add_argument('--layout', choices=['atlas', 'general'], default='general')
  a = p.parse_args()
  replay(a.manifest, a.root, a.output, View[a.anchor], a.start, a.count, a.fps, a.margin_ms, a.layout)
