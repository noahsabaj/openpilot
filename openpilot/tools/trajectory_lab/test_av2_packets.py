import shutil
import subprocess

import cv2
import numpy as np
import pytest
from . import av2_packets as a
from .packets import rgb
from .review import encode_video


@pytest.fixture
def shades(tmp_path):
  """A frame of one flat color for each shade, and a projection that leaves it unchanged."""
  y, x = np.indices((256, 512), dtype=np.float32)

  def make(bgr, **options):
    path = tmp_path / 'frame.png'
    cv2.imwrite(str(path), np.full((256, 512, 3), bgr, np.uint8))
    return a.encode(path, (x, y, (256, 512), 1.0), **options)

  return make


def test_default_encoding_keeps_the_limited_range_of_the_sealed_inputs(shades):
  assert np.unique(shades((0, 0, 0))[:4]).tolist() == [16]
  assert np.unique(shades((255, 255, 255))[:4]).tolist() == [235]


def test_full_range_encoding_returns_the_original_colors(shades):
  for color in [(0, 0, 0), (255, 255, 255), (200, 90, 30), (10, 40, 220)]:
    packed = shades(color, full_range=True)
    assert packed.shape == (6, 128, 256) and packed.dtype == np.uint8
    assert np.abs(np.asarray(rgb(packed)).astype(int) - color[::-1]).max() <= 2


def test_index_records_the_encoding(tmp_path, monkeypatch):
  for name in ('cards', 'sealed'):
    (tmp_path / name).mkdir()
  seen = []
  monkeypatch.setattr(a, 'projection', lambda *_: (None, None, None, 1.0))
  monkeypatch.setattr(a, 'encode', lambda file, proj, full_range=False: seen.append(full_range) or np.zeros((6, 128, 256), np.uint8))
  files = [[f'val/log/sensors/cameras/{camera}/{i * 50_000_000}.jpg' for camera in a.CAMERAS] for i in range(41)]
  assert a.make_one(files, tmp_path, tmp_path, 'E01')['encoding'] == 'limited range'
  assert a.make_one(files, tmp_path, tmp_path, 'E01', full_range=True)['encoding'] == 'full range'
  assert seen == [False] * 82 + [True] * 82


def test_review_video_is_marked_full_range(tmp_path):
  if not shutil.which('ffprobe'):
    pytest.skip('ffprobe is missing')
  pairs = np.full((3, 2, 6, 128, 256), 128, np.uint8)
  for full, expected in ((True, 'pc'), (False, 'unknown')):
    encode_video(pairs, tmp_path / 'clip.mp4', 5, full)
    probe = ['ffprobe', '-v', 'error', '-show_entries', 'stream=color_range', '-of', 'csv=p=0', tmp_path / 'clip.mp4']
    shown = subprocess.run(probe, capture_output=True, text=True)
    assert shown.stdout.strip() == expected
