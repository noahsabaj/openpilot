"""Encode AV2 evaluation replays only after a prediction file is sealed.

Future images are kept out of the image-only submissions. The FFmpeg output
is for local non-commercial inspection. Do not use review files as model input.
"""

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

from .av2_packets import CAMERAS, encode, projection, medmodel_intrinsics, sbigmodel_intrinsics
from .packets import check, digest


def raw_picture(pair):
  """Unpack two model tensors into a 1024 x 256 planar YUV420p frame."""
  check(pair.shape == (2, 6, 128, 256) and pair.dtype == np.uint8, 'invalid pair')
  y = np.empty((256, 1024), np.uint8)
  for n in range(4):
    y[n % 2 :: 2, n // 2 :: 2] = np.hstack(pair[:, n])
  return y.tobytes() + np.hstack(pair[:, 4]).tobytes() + np.hstack(pair[:, 5]).tobytes()


def encode_video(pairs, out, fps):
  check(out.suffix == '.mp4' and fps in (5, 20), 'unexpected output profile')
  temp = out.with_suffix('.partial.mp4')
  cmd = [
    'ffmpeg',
    '-y',
    '-loglevel',
    'error',
    '-f',
    'rawvideo',
    '-pix_fmt',
    'yuv420p',
    '-framerate',
    str(fps),
    '-s',
    '1024x256',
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
    '20',
    '-g',
    str(min(10, fps)),
    '-threads',
    '2',
    '-preset',
    'veryfast',
    '-movflags',
    '+faststart',
    str(temp),
  ]
  with subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc:
    for row in pairs:
      enc.stdin.write(raw_picture(row))
    enc.stdin.close()
    check(enc.wait() == 0, 'encoding failed')
  temp.replace(out)


def render(root, raw, future, destination):
  cv2.setNumThreads(1)
  index = json.loads((root / 'task/sealed/index.json').read_text())
  locks = json.loads((root / 'receipt.json').read_text())
  check(locks['index'] == digest(root / 'task/sealed/index.json') and locks['selection'] == digest(root / 'selection.json'), 'input identity mismatch')
  frames = json.loads(future.read_text())
  inputs = json.loads((root / 'selected_files.json').read_text())
  meta = json.loads((root / 'selection.json').read_text())
  (destination / 'clips').mkdir(parents=True, exist_ok=True)
  (destination / 'labels').mkdir(exist_ok=True)
  for i, (key, config) in enumerate(sorted(index.items())):
    check(key.startswith(('E', 'S')) and len(key) == 3 and key[1:].isdecimal(), 'invalid case')
    base = (raw / meta[key]['record']).resolve()
    check(base.is_relative_to(raw.resolve()), 'invalid recording')
    out = destination / 'clips' / (key + '.mp4')
    pic = destination / 'labels' / (key + '.jpg')
    refs = inputs[key]
    sources = frames[key]['pairs']
    check(len(sources) == 25 and all(len(v) == 2 for v in sources), 'missing review images')
    reproj = [projection(base, cam, k) for cam, k in zip(CAMERAS, (medmodel_intrinsics, sbigmodel_intrinsics), strict=True)]
    blocks = []
    for j, source in enumerate(sources):
      views = []
      for n, file in enumerate(source):
        path = (raw / file).resolve()
        check(path.parent == base / 'sensors' / 'cameras' / CAMERAS[n], 'invalid source view')
        check(abs(int(path.stem) - (int(config['stamp']) + (j + 1) * 200_000_000)) <= 55_000_000, 'bad frame time')
        views.append(encode(path, reproj[n]))
      blocks.append(views)
    p = root / 'task/sealed' / (key + '.npy')
    check(digest(p) == config['paired_sha256'], 'past images changed')
    past = np.load(p, allow_pickle=False)
    combined = np.concatenate([past[::4], np.array(blocks)])
    check(combined.shape == (36, 2, 6, 128, 256) and np.array_equal(combined[10], past[-1]), 'invalid anchor')
    encode_video(combined, out, 5)
    panels = []
    for slot in (0, -1):
      source = (raw / refs[slot][0]).resolve()
      check(source.parent == base / 'sensors' / 'cameras' / CAMERAS[0], 'invalid annotation image')
      img = cv2.imread(str(source))
      check(img is not None, 'missing annotation frame')
      panels.append(cv2.resize(img[290:1330], (1085, 728), interpolation=cv2.INTER_AREA))
    check(cv2.imwrite(str(pic), np.vstack(panels), [int(cv2.IMWRITE_JPEG_QUALITY), 94]), 'failed annotation export')
    if (i + 1) % 5 == 0:
      print(i + 1, 'review clips', flush=True)


if __name__ == '__main__':
  p = argparse.ArgumentParser(description=__doc__)
  for field in ('root', 'raw', 'future', 'destination'):
    p.add_argument(field, type=Path)
  args = p.parse_args()
  render(args.root, args.raw, args.future, args.destination)
