"""Bench-only ingestion of local USB cameras into independent VisionIPC views.

Device IDs must be supplied explicitly. This module does not enumerate devices,
use the network, open vehicle interfaces or write captured imagery to disk.
"""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import queue
import sys
import threading
import time
import numpy as np
from .lens import load_rig
from .rig import View, require
from .transport import ReplayBus, Receiver, to_nv12


@dataclass(frozen=True)
class Format:
  view: View
  width: int
  height: int


def assignment(specs):
  ids = {}
  for spec in specs:
    name, sep, idx = spec.partition('=')
    if not sep or name not in View.__members__ or not idx.isdecimal() or int(idx) > 255:
      raise ValueError('Expected ROLE=integer-device-index')
    role = View[name]
    require(role not in ids and int(idx) not in ids.values(), 'duplicate view or device')
    ids[role] = int(idx)
  require(len(ids) > 0, 'explicit device assignments required')
  return ids


def open_device(idx):
  import cv2

  backend = {'darwin': cv2.CAP_AVFOUNDATION, 'linux': cv2.CAP_V4L2}.get(sys.platform)
  require(backend is not None, 'USB adapter supports macOS and Linux')
  return cv2.VideoCapture(idx, backend)


def relay(mapping, formats, seconds, *, opener=open_device, clock=time.monotonic_ns, max_age_ms=125, queue_depth=12, preview=None, announce=print):
  require(0 < seconds <= 600 and 0 < max_age_ms <= 1000 and 1 <= queue_depth <= 128, 'unreasonable timing')
  require(mapping and mapping.keys() == formats.keys(), 'invalid camera mapping')
  require(
    all(
      isinstance(v, View) and fmt.view == v and fmt.width % 2 == fmt.height % 2 == 0 and 2 <= fmt.width <= 4096 and 2 <= fmt.height <= 4096
      for v, fmt in formats.items()
    ),
    'bad format',
  )
  require(len(set(mapping.values())) == len(mapping) and all(type(i) is int and 0 <= i <= 255 for i in mapping.values()), 'local device indices required')
  require(sum(f.width * f.height for f in formats.values()) <= 20_000_000, 'camera memory budget')
  if preview is not None:
    require(
      preview.cameras.keys() == formats.keys()
      and all(preview.cameras[v].width == formats[v].width and preview.cameras[v].height == formats[v].height for v in formats),
      'preview calibration does not match camera formats',
    )
  bus = ReplayBus(formats)
  client = Receiver(bus.name, formats)
  announce(json.dumps({'service': bus.name, 'streams': {v.name: int(v) for v in formats}, 'clock': 'host monotonic arrival time'}))
  inbox = queue.Queue(maxsize=queue_depth)
  stop = threading.Event()
  done = {v: threading.Event() for v in mapping}
  stats = {v: {'accepted': 0, 'late': 0, 'discarded': 0, 'error': None} for v in mapping}

  def worker(v):
    camera = None
    try:
      camera = opener(mapping[v])
      if not camera.isOpened():
        raise RuntimeError('unable to open')
      k = 0
      while not stop.is_set():
        ok, img = camera.read()
        ts = clock()
        if not ok:
          raise RuntimeError('stream ended')
        fmt = formats[v]
        if img is None or img.dtype != np.uint8 or img.shape != (fmt.height, fmt.width, 3):
          raise ValueError('device output dimensions differ from declared format')
        blob = to_nv12(img)
        try:
          inbox.put_nowait((v, k, ts, blob))
        except queue.Full:
          stats[v]['discarded'] += 1
        k += 1
    except Exception as exc:
      stats[v]['error'] = str(exc)
    finally:
      if camera is not None:
        camera.release()
      done[v].set()

  workers = [threading.Thread(target=worker, args=(v,), daemon=True) for v in mapping]
  until = clock() + int(seconds * 1e9)
  try:
    for w in workers:
      w.start()
    while clock() < until:
      try:
        v, idx, t, data = inbox.get(timeout=0.05)
      except queue.Empty:
        if preview is not None and not preview.tick(clock()):
          break
        if all(x.is_set() for x in done.values()):
          break
        continue
      if not 0 <= clock() - t <= max_age_ms * 1e6:
        stats[v]['late'] += 1
        if preview is not None and not preview.tick(clock()):
          break
        continue
      crc = bus.publish(v, idx, t, data)
      payload = client.receive(v, idx, t, crc)
      stats[v]['accepted'] += 1
      if preview is not None:
        preview.offer(v, t, payload)
        if not preview.tick(clock()):
          break
  finally:
    stop.set()
    for w in workers:
      w.join(timeout=0.6)
    for v, w in zip(mapping, workers, strict=True):
      if w.is_alive():
        stats[v]['error'] = 'device did not return from read'
  return {k.name: v for k, v in stats.items()}


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument('--device', action='append', required=True, metavar='ROLE=INDEX')
  p.add_argument('--seconds', type=float, default=10.0)
  p.add_argument('--width', type=int, required=True)
  p.add_argument('--height', type=int, required=True)
  p.add_argument('--rig', type=Path)
  p.add_argument('--preview', action='store_true')
  p.add_argument('--detector', type=Path, help='Optional YOLOX-S ONNX path for live BEV track & sidecar HUD')
  p.add_argument('--detector-threads', type=int, default=2)
  args = p.parse_args()
  if args.preview and not args.rig:
    p.error('--preview requires --rig')
  if args.detector and not args.preview:
    p.error('--detector requires --preview')
  mapping = assignment(args.device)
  formats = {v: Format(v, args.width, args.height) for v in mapping}
  preview = None
  try:
    if args.preview:
      from .preview import Preview

      rig = load_rig(args.rig)
      require(all(v in rig for v in mapping), 'rig is missing one or more assigned camera roles')
      det = None
      if args.detector:
        from .detector import Detector

        det = Detector(args.detector, args.detector_threads)
      preview = Preview({v: rig[v] for v in mapping}, detector=det)
    info = relay(mapping, formats, args.seconds, preview=preview, announce=lambda x: print(x, flush=True))
  finally:
    if preview is not None:
      preview.close()
  if preview is not None:
    preview.check()
  print(json.dumps(info, indent=2))
  return int(any(r['error'] or not r['accepted'] for r in info.values()))


if __name__ == '__main__':
  sys.exit(main())
