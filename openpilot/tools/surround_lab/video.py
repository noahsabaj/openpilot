"""Raw frames piped to x264. The finished file replaces an older one only after the encoder succeeds."""

import contextlib
from contextlib import contextmanager
from pathlib import Path
import subprocess
import tempfile


@contextmanager
def video_writer(path, *, fps, size, pix_fmt, crf, gop=None, preset='veryfast', extra=()):
  """Yield a pipe that takes raw frames. `extra` holds more ffmpeg output options."""
  path = Path(path)
  partial = path.with_suffix('.partial' + path.suffix)
  width, height = size
  source = ['-f', 'rawvideo', '-pix_fmt', pix_fmt, '-framerate', str(fps), '-s', f'{width}x{height}', '-i', '-']
  codec = ['-an', '-map_metadata', '-1', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', str(crf), '-preset', preset, '-movflags', '+faststart']
  if gop is not None:
    codec += ['-g', str(gop)]
  with tempfile.TemporaryFile() as log:

    def failure():
      log.seek(0)
      return RuntimeError('ffmpeg failed: ' + log.read().decode(errors='replace').strip()[-800:])

    encoder = subprocess.Popen(
      ['ffmpeg', '-y', '-loglevel', 'error', *source, *codec, *extra, str(partial)], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log
    )
    try:
      try:
        yield encoder.stdin
        encoder.stdin.close()
      except BrokenPipeError as exc:
        raise failure() from exc
      if encoder.wait(timeout=120) != 0:
        raise failure()
      partial.replace(path)
    finally:
      encoder.kill()
      with contextlib.suppress(OSError):
        encoder.stdin.close()
      encoder.wait()
      partial.unlink(missing_ok=True)
