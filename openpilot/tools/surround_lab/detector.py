"""Optional YOLOX-S observations on each replay channel. No driving-model or control messages.

Weights from the upstream YOLOX 0.1.1rc0 ONNX release, supplied by the user at runtime.
The coordinates refer to each resized lab camera before warping or compositing.
"""

import argparse
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from .rig import View, load_rig, require
from .replay import camera_files, read_image
from .transport import ReplayBus, Receiver, to_nv12, from_nv12

YOLOX_S_SHA256 = 'c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063'
CLASSES = {0: 'person', 1: 'bicycle', 2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck'}
GROUPS = {'person': 'person', 'car': 'vehicle', 'bus': 'vehicle', 'truck': 'vehicle'}


def input_image(image):
  h, w = image.shape[:2]
  scale = 640 / max(h, w)
  buf = np.full((640, 640, 3), 114, np.uint8)
  nh, nw = int(h * scale), int(w * scale)
  buf[:nh, :nw] = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
  return np.ascontiguousarray(buf.transpose(2, 0, 1)[None], dtype=np.float32), scale


def grid():
  cells = []
  for stride in (8, 16, 32):
    y, x = np.indices((640 // stride, 640 // stride), dtype='f')
    cells.append(np.column_stack([x.ravel(), y.ravel(), np.full(y.size, stride, 'f')]))
  return np.concatenate(cells)


def decode(raw, scale, width, height, threshold=0.35):
  require(raw.shape == (1, 8400, 85) and np.isfinite(raw).all(), 'unexpected detector output')
  rows = raw[0]
  c = rows[:, 5:].argmax(axis=-1)
  prob = rows[:, 4] * rows[np.arange(len(rows)), c + 5]
  keep = (prob >= threshold) & np.isin(c, list(CLASSES))
  if not keep.any():
    return []
  stride = grid()[keep]
  mid = (rows[keep, :2] + stride[:, :2]) * stride[:, 2:] / scale
  sizes = np.exp(np.clip(rows[keep, 2:4], -12, 12)) * stride[:, 2:] / scale
  rect = np.column_stack([mid - sizes * 0.5, sizes])
  probs = prob[keep]
  indices = c[keep]
  selected = cv2.dnn.NMSBoxes(rect.tolist(), probs.tolist(), threshold, 0.45)
  out = []
  for i in np.array(selected, dtype=int).reshape(-1):
    x, y, w, h = rect[i]
    box = [max(float(x), 0), max(float(y), 0), min(float(x + w), width), min(float(y + h), height)]
    if box[2] - box[0] < 2 or box[3] - box[1] < 2:
      continue
    out.append({'label': CLASSES[indices[i]], 'confidence': round(float(probs[i]), 6), 'box': [round(z, 2) for z in box]})
  return out


class Detector:
  def __init__(self, weights, threads):
    import onnxruntime as ort

    require(1 <= threads <= 16, 'thread count')
    with weights.open('rb') as source:
      require(hashlib.file_digest(source, 'sha256').hexdigest() == YOLOX_S_SHA256, 'unexpected detector model')
    settings = ort.SessionOptions()
    settings.intra_op_num_threads = threads
    settings.inter_op_num_threads = 1
    settings.log_severity_level = 3
    self.model = ort.InferenceSession(str(weights), settings, providers=['CPUExecutionProvider'])

  def __call__(self, image):
    data, ratio = input_image(image)
    raw = self.model.run(['output'], {'images': data})[0]
    h, w = image.shape[:2]
    return decode(raw, ratio, w, h)


def run(manifest, root, alignment, weights, output, *, threads=2):
  cv2.setNumThreads(1)
  rig = load_rig(manifest)
  specs = {View[k['role']]: k for k in json.loads(manifest.read_text())['cameras']}
  table = {k: camera_files(root, specs[k]) for k in rig}
  rows = json.loads(alignment.read_text())
  anchor = View[rows['anchor']]
  require('start' in rows or 'first_reference_ns' in rows, 'alignment has no start')
  first = rows['first_reference_ns'] if 'first_reference_ns' in rows else sorted(table[anchor])[rows['start']]
  transfer = ReplayBus(rig)
  receiver = Receiver(transfer.name, rig)
  net = Detector(weights, threads)
  results = []
  for frame in rows['frames']:
    ix = frame['index']
    require(ix == len(results), 'frame order')
    ref = first + round(frame['relative_ms'] * 1e6)
    cameras = {}
    for role, delta in frame['skew_ms'].items():
      key = View[role]
      ts = ref + round(delta * 1e6)
      cam = rig[key]
      require(ts in table[key], 'input timestamp no longer matches')
      im = read_image(table[key][ts], cam, specs[key].get('source_size', [cam.width, cam.height]))
      blob = to_nv12(im)
      crc = transfer.publish(key, ix, ts, blob)
      received = receiver.receive(key, ix, ts, crc)
      require(received == blob, 'frame changed in transport')
      detections = net(from_nv12(received, cam.width, cam.height))
      cameras[role] = {'ns': ts, 'detections': detections}
    results.append(cameras)
    if (ix + 1) % 20 == 0:
      print(ix + 1, 'groups processed', flush=True)
  payload = {'model': 'YOLOX-S', 'sha256': YOLOX_S_SHA256, 'minimum_score': 0.35, 'nms_iou': 0.45, 'frames': results}
  output.write_text(json.dumps(payload, separators=(',', ':'), allow_nan=False) + '\n')


if __name__ == '__main__':
  p = argparse.ArgumentParser(description=__doc__)
  for key in ('manifest', 'root', 'alignment', 'weights', 'output'):
    p.add_argument(key, type=Path)
  p.add_argument('--threads', type=int, default=2)
  a = p.parse_args()
  run(a.manifest, a.root, a.alignment, a.weights, a.output, threads=a.threads)
