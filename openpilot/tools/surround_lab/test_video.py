"""The video at the final path is replaced only by a complete one."""

import shutil

import numpy as np
import pytest

from .video import video_writer

FRAME = np.full((48, 64, 3), 90, np.uint8).tobytes()
PROFILE = {'fps': 20, 'size': (64, 48), 'pix_fmt': 'bgr24', 'crf': 23}


def fake_ffmpeg(folder, monkeypatch, script):
  tool = folder / 'bin' / 'ffmpeg'
  tool.parent.mkdir()
  tool.write_text('#!/bin/sh\n' + script + '\n')
  tool.chmod(0o755)
  monkeypatch.setenv('PATH', f'{tool.parent}:/usr/bin:/bin')


@pytest.mark.skipif(shutil.which('ffmpeg') is None, reason='needs ffmpeg')
def test_success_and_interrupted_loop(tmp_path):
  path = tmp_path / 'surround.mp4'
  with video_writer(path, gop=5, **PROFILE) as pipe:
    for _ in range(10):
      pipe.write(FRAME)
  good = path.read_bytes()
  assert b'ftyp' in good[:16]
  with pytest.raises(ValueError, match='mismatch'):
    with video_writer(path, **PROFILE) as pipe:
      pipe.write(FRAME)
      raise ValueError('payload round trip mismatch')
  assert path.read_bytes() == good and list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize('script', ['echo no encoder >&2; exit 1', 'cat >/dev/null; echo no encoder >&2; exit 1'])
def test_encoder_failure_is_reported(tmp_path, monkeypatch, script):
  fake_ffmpeg(tmp_path, monkeypatch, script)
  path = tmp_path / 'clip.mp4'
  path.write_bytes(b'older')
  with pytest.raises(RuntimeError, match='no encoder'):
    with video_writer(path, **PROFILE) as pipe:
      for _ in range(50):
        pipe.write(FRAME)
  assert path.read_bytes() == b'older'
