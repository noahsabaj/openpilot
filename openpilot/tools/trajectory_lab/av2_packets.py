"""Adapt calibrated Argoverse 2 imagery to the two road views for a separate transfer test.

Argoverse 2 is copyright Argo AI, LLC, available for non-commercial use under
CC BY-NC-SA 4.0. See https://www.argoverse.org/about.html and
https://creativecommons.org/licenses/by-nc-sa/4.0/. No data is included here.
"""

import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import pyarrow.feather as ft
from scipy.spatial.transform import Rotation
from openpilot.common.transformations.model import medmodel_intrinsics, sbigmodel_intrinsics
from .packets import check, digest, sheet

CAMERAS = ('ring_front_center', 'stereo_front_left')


def projection(folder, name, out_k):
  """Match angular rays. Camera centers and pitch dynamics still differ from a comma device."""

  def params(file):
    rows = ft.read_table(folder / 'calibration' / file).to_pylist()
    return next(x for x in rows if x['sensor_name'] == name)

  cfg = params('intrinsics.feather')
  pose = params('egovehicle_SE3_sensor.feather')
  r = Rotation.from_quat([pose[k] for k in ('qx', 'qy', 'qz', 'qw')]).as_matrix()
  k = np.array([[cfg['fx_px'], 0, cfg['cx_px']], [0, cfg['fy_px'], cfg['cy_px']], [0, 0, 1]])
  # The target camera's right-down-forward basis expressed in forward-left-up.
  basis = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
  h = k @ r.T @ basis @ np.linalg.inv(out_k)
  y, x = np.indices((256, 512))
  rays = h @ np.stack([x.ravel(), y.ravel(), np.ones(x.size)])
  check(rays[2].min() > 0, 'expected forward cameras')
  u, v = (rays[:2] / rays[2]).reshape(2, 256, 512).astype(np.float32)
  shape = (cfg['height_px'], cfg['width_px'])
  inside = (u >= 0) & (u <= shape[1] - 1) & (v >= 0) & (v <= shape[0] - 1)
  check(inside.mean() > 0.99, 'insufficient angular support')
  return u, v, shape, float(inside.mean())


def encode(file, proj, full_range=False):
  """Pack one frame as a model tensor.

  By default brightness spans 16-235 (limited range). All E and S inputs, the AV2 probe and student training sets and the
  new-roads forecasts were made that way. Openpilot recordings, the cards and the simulator use 0-255 (full range), so these
  frames reach the networks with less contrast. Use `full_range` for new data only.
  """
  u, v, shape, _ = proj
  image = cv2.imread(str(file), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
  check(image is not None and image.shape[:2] == shape, 'source image shape')
  crop = cv2.remap(image, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
  if full_range:
    ycc = np.asarray(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)).convert('YCbCr'))
    y = ycc[:, :, 0]
    a, b = np.moveaxis((ycc[:, :, 1:].reshape(128, 2, 256, 2, 2).sum(axis=(1, 3), dtype=np.uint16) + 2) // 4, -1, 0).astype(np.uint8)
  else:
    planes = cv2.cvtColor(crop, cv2.COLOR_BGR2YUV_I420)
    y = planes[:256]
    a, b = planes[256:].reshape(2, 128, 256)
  return np.stack([y[::2, ::2], y[1::2, ::2], y[::2, 1::2], y[1::2, 1::2], a, b])


def make_one(files, root, dest, code, full_range=False):
  check(len(files) == 41, 'expected 41 pairs')
  folder = (root / files[0][0]).parents[3]
  check(folder.resolve().is_relative_to(root.resolve()), 'unexpected source')
  transforms = [projection(folder, camera, k) for camera, k in zip(CAMERAS, (medmodel_intrinsics, sbigmodel_intrinsics), strict=True)]
  frames = np.empty((41, 2, 6, 128, 256), dtype=np.uint8)
  clock = np.empty((41, 2), dtype=np.int64)
  for i, pair in enumerate(files):
    check(len(pair) == 2, 'pair length')
    for side, file in enumerate(pair):
      path = root / file
      check(path.parent.resolve() == (folder / 'sensors' / 'cameras' / CAMERAS[side]).resolve(), 'wrong camera')
      clock[i, side] = int(path.stem)
      frames[i, side] = encode(path, transforms[side], full_range)
  skew_ms = abs(clock[:, 1] - clock[:, 0]).max() * 1e-6
  check(skew_ms < 10 and np.max(abs(np.diff(clock, axis=0) * 1e-6 - 50)) < 2, 'unpaired clocks')
  pic = dest / 'cards' / (code + '.jpg')
  data = dest / 'sealed' / (code + '.npy')
  sheet(frames, code, pic)
  np.save(data, frames, allow_pickle=False)
  return {
    'card_sha256': digest(pic),
    'paired_sha256': digest(data),
    'stamp': int(clock[-1, 0]),
    'max_skew_ms': float(skew_ms),
    'encoding': 'full range' if full_range else 'limited range',
    'image_support': [t[-1] for t in transforms],
  }


def prepare(inputs, root, dest, full_range=False):
  cv2.setNumThreads(1)
  files = json.loads(inputs.read_text())
  (dest / 'cards').mkdir(exist_ok=True, parents=True)
  (dest / 'sealed').mkdir(mode=0o700, exist_ok=True)
  manifest = {}
  for i, (key, pairs) in enumerate(sorted(files.items())):
    check(key in (f'E{i + 1:02d}', f'S{i + 1:02d}'), 'bad code')
    manifest[key] = make_one(pairs, root, dest, key, full_range)
    if (i + 1) % 10 == 0:
      print(i + 1, 'past-only cards ready', flush=True)
  (dest / 'sealed' / 'index.json').write_text(json.dumps(manifest, sort_keys=True, indent=2) + '\n')
  (dest / 'card-manifest.json').write_text(json.dumps({k: v['card_sha256'] for k, v in manifest.items()}, indent=2) + '\n')


if __name__ == '__main__':
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument('inputs', type=Path)
  p.add_argument('root', type=Path)
  p.add_argument('dest', type=Path)
  p.add_argument('--full-range', action='store_true', help='0-255 brightness, as in openpilot recordings')
  a = p.parse_args()
  prepare(a.inputs, a.root, a.dest, a.full_range)
