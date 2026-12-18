"""Prepare segregated, image-only prediction packets from paired openpilot CI data.

The public directory contains past-only crops, no ground truth, paths or telemetry.
Do not reveal the private directory until an external entry is frozen.
"""

from __future__ import annotations
import argparse
import bz2
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import zstandard as zstd

from openpilot.cereal import log
from openpilot.common.transformations.camera import DEVICE_CAMERAS
from openpilot.common.transformations.model import get_warp_matrix

FIXTURES = json.loads(Path(__file__).with_name("fixtures.json").read_text())
FIXED = (160, 540, 920)
EXTRA = tuple(range(320, 381, 10)) + tuple(range(700, 761, 10))
SAMPLES = (0, 10, 20, 30, 40)


def check(ok, message):
  if not ok:
    raise ValueError(message)


def digest(p: Path):
  with p.open("rb") as f:
    return hashlib.file_digest(f, "sha256").hexdigest()


def get_events(p):
  if p.suffix == ".zst":
    with p.open("rb") as src, zstd.ZstdDecompressor().stream_reader(src) as reader:
      data = reader.read()
  elif p.suffix == ".bz2":
    data = bz2.decompress(p.read_bytes())
  else:
    raise ValueError("Expected a local zst or bz2 log")
  yield from log.Event.read_multiple_bytes(data)


def read_segment(folder, spec):
  cams = [[], []]
  calib, state, angular = [], [], []
  sensor, rig = set(), set()
  for m in get_events(folder / spec["log"]):
    k = m.which()
    t = m.logMonoTime
    if k in ("narrowRoadEncodeIdx", "wideRoadEncodeIdx"):
      c = getattr(m, k)
      check(c.segmentNum == spec["segment"], "segment number mismatch")
      cams[int(k.startswith("wide"))].append((c.segmentId, c.frameId, c.timestampSof, c.timestampEof))
    elif k == "narrowRoadCameraState":
      sensor.add(str(m.narrowRoadCameraState.sensor))
    elif k == "deviceState":
      rig.add(str(m.deviceState.deviceType))
    elif k == "extrinsicsCalibration" and m.valid:
      c = m.extrinsicsCalibration
      status = str(c.calStatus)
      calibrated = status == 'calibrated' or (status == 'uncalibrated' and c.deprecated.calStatus == 1 and c.validBlocks > 0)
      if calibrated and len(c.rpyCalib) == 3:
        calib.append((t, *c.rpyCalib))
    elif k == "carState" and m.valid and m.carState.canValid:
      state.append((t, m.carState.vEgo))
    elif k == "deviceMotion" and m.valid:
      a = m.deviceMotion.angularVelocityDevice
      if a.valid:
        angular.append((t, a.x, a.y, a.z))
    elif k == 'liveLocationKalmanDEPRECATED' and m.valid:
      a = m.liveLocationKalmanDEPRECATED.angularVelocityDevice
      if a.valid and len(a.value) == 3:
        angular.append((t, *a.value))
  check(len(rig) == len(sensor) == 1, "ambiguous sensor metadata")
  rig = (next(iter(rig)), next(iter(sensor)))
  check(rig in DEVICE_CAMERAS, "unsupported camera intrinsics")
  cam = [np.array(sorted(rows), dtype=np.int64) for rows in cams]
  n, w = cam
  check(len(n) == len(w) == 1200 and np.all(n[:, :2] == w[:, :2]), "frame IDs disagree")
  check(np.all(n[:, 0] == np.arange(1200)) and np.all(np.diff(n[:, 1]) == 1), "presentation index gap")
  check(len(state) > 0 and len(angular) > 0 and len(calib) > 0, "missing speed, motion or calibration")
  origin = n[0, 3]
  times = (n[:, 3] - origin) * 1e-9
  skew = np.maximum(np.abs(w[:, 2] - n[:, 2]), np.abs(w[:, 3] - n[:, 3])) * 1e-6
  check(np.max(np.abs(np.diff(times) - 0.05)) < 0.010 and np.max(np.abs(times - np.arange(1200) / 20)) < 0.030, "nonuniform frame period")
  check(skew.max() < 10, "camera skew exceeds ten milliseconds")
  cs = np.array(sorted(calib))
  cal = cs[np.maximum(0, np.searchsorted(cs[:, 0], n[:, 3], side='right') - 1)]
  if not np.isfinite(cal).all() or np.abs(cal[:, 1:]).max() > 0.4:
    raise ValueError("invalid camera calibration")

  def inside(rows):
    arr = np.asarray(sorted(rows), dtype=float)
    arr[:, 0] = (arr[:, 0] - origin) * 1e-9
    check(np.isfinite(arr).all(), "non-finite motion reference")
    return arr

  return {
    "t": times,
    "rpy": cal[:, 1:],
    "cal_age": (n[:, 3] - cal[:, 0]) * 1e-9,
    "ids": n[:, 1],
    "skew": skew,
    "state": inside(state),
    "gyro": inside(angular),
    "rig": rig,
  }


def valid_horizon(m, j):
  a = m["t"][j]
  cam_age = m["cal_age"][j - 40 : j + 1]
  if np.min(cam_age) < 0 or np.max(cam_age) > 1.05:
    return False
  for k in ("state", "gyro"):
    t = m[k][:, 0]
    ts = t[(t >= a - 0.15) & (t <= a + 5.15)]
    if len(ts) < 50 or ts.min() > a or ts.max() < a + 5 or np.diff(ts).max() > 0.16:
      return False
  return True


def choose(m):
  check(all(valid_horizon(m, j) for j in FIXED), "fixed window lacks valid telemetry coverage")

  def delta(j):
    now = m['t'][j]
    return float(np.diff(np.interp([now, now + 5], *m['state'].T))[0])

  more = [j for j in EXTRA if valid_horizon(m, j)]
  check(bool(more), "no challenge window")
  anchors = sorted((*FIXED, min(more, key=delta)))
  check(np.min(np.diff(anchors)) >= 140, 'windows overlap')
  return anchors


@lru_cache(maxsize=6)
def maps(rig, rpy, wide):
  config = DEVICE_CAMERAS[rig]
  camera = config.wide_road if wide else config.narrow_road
  K = camera.intrinsics
  H = get_warp_matrix(np.asarray(rpy, dtype=np.float32), K, wide).astype(np.float32)
  grids = []
  for d in [1, 2]:
    y, x = np.indices((256 // d, 512 // d), dtype=np.float32) * d
    den = (H[2, 0] * x + H[2, 1] * y + H[2, 2]) * d
    u = np.rint((H[0, 0] * x + H[0, 1] * y + H[0, 2]) / den)
    v = np.rint((H[1, 0] * x + H[1, 1] * y + H[1, 2]) / den)
    grids.append((v.clip(0, camera.height // d - 1).astype(np.int32), u.clip(0, camera.width // d - 1).astype(np.int32)))
  return grids


def pack(frame, rig, rpy, wide):
  camera = DEVICE_CAMERAS[rig].wide_road if wide else DEVICE_CAMERAS[rig].narrow_road
  check(frame.format.name == 'yuv420p' and (frame.width, frame.height) == camera.size, 'unexpected YUV layout')
  planes = [np.frombuffer(p, dtype=np.uint8).reshape(-1, p.line_size)[: p.height, : p.width] for p in frame.planes]
  yi, uv = maps(rig, tuple(rpy), wide)
  y = planes[0][yi]
  return np.stack([y[0::2, 0::2], y[1::2, 0::2], y[0::2, 1::2], y[1::2, 1::2], planes[1][uv], planes[2][uv]])


def rgb(p):
  y = np.empty((256, 512), np.uint8)
  for q in range(4):
    y[q % 2 :: 2, q // 2 :: 2] = p[q]
  uv = p[4:].repeat(2, axis=1).repeat(2, axis=2)
  return Image.fromarray(np.dstack((y, uv[0], uv[1])), mode='YCbCr').convert('RGB')


def sheet(images, code, out):
  result = Image.new('RGB', (1024, 1410), '#141923')
  draw = ImageDraw.Draw(result)
  font = ImageFont.load_default(size=17)
  for j, k in enumerate(SAMPLES):
    y = j * 282
    for col, view in enumerate(('Narrow', 'Wide')):
      draw.text((col * 512 + 10, y + 4), f'{code}     {view}      t = {(k - 40) / 20:+.1f} s', font=font, fill='#eaf7ff')
      result.paste(rgb(images[k, col]), (col * 512, y + 26))
  result.save(out, quality=95, subsampling=0)


def make_packet(folder, spec, key, packet_ids, work):
  import av

  m = read_segment(folder, spec)
  anchors = choose(m)
  refs = {}
  for code, j in zip(packet_ids, anchors, strict=True):
    start = j - 40
    refs[code] = {
      "source": key,
      "anchor": j,
      "panel": 'fixed' if j in FIXED else 'enriched',
      "source_frame": int(m['ids'][j]),
      "max_pair_skew_ms": float(m['skew'][start : j + 1].max()),
      "rig": m['rig'],
      "start_frame": start,
      "offsets_s": (m['t'][start : j + 1] - m['t'][j]).tolist(),
    }
  wanted = {j - 40 + k: (i, k) for i, j in enumerate(anchors) for k in range(41)}
  paired = np.empty((len(anchors), 41, 2, 6, 128, 256), dtype=np.uint8)
  for side, file in enumerate(['fcamera.hevc', 'ecamera.hevc']):
    matched = 0
    with av.open(str(folder / file), format='hevc') as cont:
      stream = cont.streams.video[0]
      stream.codec_context.thread_count = 2
      for ix, f in enumerate(cont.decode(stream)):
        if ix in wanted:
          i, k = wanted[ix]
          matched += 1
          paired[i, k, side] = pack(f, m['rig'], m['rpy'][ix], bool(side))
      check(matched == 41 * len(anchors) and ix == 1199, 'source video truncated')
  for idx, code in enumerate(packet_ids):
    sheet(paired[idx], code, work / 'cards' / (code + '.jpg'))
    np.save(work / 'sealed' / (code + '.npy'), paired[idx], allow_pickle=False)
    refs[code]['card_sha256'] = digest(work / 'cards' / (code + '.jpg'))
    refs[code]['paired_sha256'] = digest(work / 'sealed' / (code + '.npy'))
  np.savez(work / 'sealed' / (key + '.npz'), **m)
  return refs


def prepare(raw, work):
  (work / 'cards').mkdir(parents=True, exist_ok=True)
  (work / 'sealed').mkdir(mode=0o700, exist_ok=True)
  keys = sorted(FIXTURES)
  order = np.random.default_rng(12417)
  ids = {key: [] for key in keys}
  for rnd in range(4):
    for i, key in enumerate(order.permutation(keys)):
      ids[key].append(f'C{len(keys) * rnd + i + 1:02d}')
  refs = {}
  for key in keys:
    rec = make_packet(raw / key, FIXTURES[key], key, ids[key], work)
    refs.update(rec)
    print(key, len(rec), 'past-only cards', flush=True)
  check(len(refs) == 32, 'expected 32 examples')
  (work / 'sealed' / 'index.json').write_text(json.dumps(refs, sort_keys=True, indent=2) + '\n')
  (work / 'card-manifest.json').write_text(json.dumps({k: v['card_sha256'] for k, v in sorted(refs.items())}, indent=2) + '\n')


if __name__ == '__main__':
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument('raw', type=Path)
  p.add_argument('output', type=Path)
  args = p.parse_args()
  prepare(args.raw, args.output)
