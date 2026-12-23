"""MP4 export for simulator frames."""

from __future__ import annotations

from pathlib import Path
import subprocess

import cv2
import numpy as np

from openpilot.tools.surround_lab.video import video_writer


def _write_mp4_h264(frames_bgr: list[np.ndarray], out_path: Path, fps: int = 20) -> None:
  out_path.parent.mkdir(parents=True, exist_ok=True)
  h, w = frames_bgr[0].shape[:2]
  try:
    with video_writer(out_path, fps=fps, size=(w, h), pix_fmt='bgr24', crf=23, preset='medium') as pipe:
      for f in frames_bgr:
        pipe.write(f.tobytes())
    return
  except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
    print(f'{exc}\nFalling back to the OpenCV encoder for {out_path}', flush=True)
  vw = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*'mp4v'), float(fps), (w, h))
  if not vw.isOpened():
    raise RuntimeError(f'could not encode {out_path}')
  for f in frames_bgr:
    vw.write(f)
  vw.release()
