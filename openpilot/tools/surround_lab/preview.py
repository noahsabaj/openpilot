"""Stationary bench preview of isolated VisionIPC feeds with explicit freshness limits.

This tool has no road or vehicle interface. It is unsuitable as a driving display.
The timing rule uses host arrival, never assuming equal USB capture latency.
"""

from collections import deque
import numpy as np
import cv2

from .rig import Projector, directions, ground, require
from .transport import from_nv12

INK = (228, 240, 244)
ACCENT = (194, 229, 95)
GAP = (114, 171, 255)
DARK = (22, 17, 12)


class Window:
  """Take the newest coherent set near the leading arrival. Each frame is consumed at most once."""

  def __init__(self, cameras, *, tolerance_ms=25, expire_ms=125):
    require(cameras and 0 <= tolerance_ms < expire_ms <= 1000, 'invalid window')
    self.pending = {role: deque(maxlen=3) for role in cameras}
    self.previous = dict.fromkeys(cameras, -1)
    self.tolerance = round(tolerance_ms * 1e6)
    self.expire = round(expire_ms * 1e6)
    self.last_batch = -1

  def accept(self, role, timestamp, payload):
    require(role in self.pending and type(timestamp) is int and timestamp > self.previous[role], 'invalid frame order')
    self.previous[role] = timestamp
    self.pending[role].append((timestamp, payload))

  def take(self, now):
    for queue in self.pending.values():
      while queue and (now - queue[0][0] > self.expire or queue[0][0] <= self.last_batch):
        queue.popleft()
    newest = max((q[-1][0] for q in self.pending.values() if q), default=-1)
    if newest < 0:
      return {}
    require(now >= newest, 'future host timestamp')
    batch = {}
    for role, q in self.pending.items():
      if q and newest - q[-1][0] <= self.tolerance:
        batch[role] = q[-1]
      q.clear()
    self.last_batch = newest
    return batch


def text(im, message, x, y, scale=0.54, color=INK):
  cv2.putText(im, message, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


class Preview:
  name = 'Drive Lab / Bench only'

  def __init__(self, cameras, *, display=None):
    self.cameras = cameras
    self.window = Window(cameras)
    self.project = Projector(cameras, directions(1280, 136), parallel=True)
    self.bird = Projector(cameras, ground(402, 0.055))
    self.shown_at = None
    self.present = self._screen if display is None else display
    self.next_paint = 0
    self.own = display is None
    if self.own:
      if hasattr(cv2, 'currentUIFramework'):
        require(bool(cv2.currentUIFramework()), 'a window-enabled OpenCV build is needed for --preview')
      cv2.namedWindow(self.name, cv2.WINDOW_NORMAL)
      cv2.resizeWindow(self.name, 1280, 640)

  def _screen(self, img):
    if img is not None:
      cv2.imshow(self.name, img)
    return cv2.waitKey(1) & 255 not in (27, ord('q')) and cv2.getWindowProperty(self.name, cv2.WND_PROP_VISIBLE) >= 1

  def render(self, batch):
    frames = {k: from_nv12(buf, self.cameras[k].width, self.cameras[k].height) for k, (_, buf) in batch.items()}
    output = np.full((640, 1280, 3), DARK, dtype=np.uint8)
    pano, mask = self.project.render(frames)
    bview, _ = self.bird.render(frames)
    output[47:183] = pano
    output[214:616, 868:1270] = bview
    times = [ts for ts, _ in batch.values()]
    info = f'{(max(times) - min(times)) / 1e6:.1f} ms host span' if times else 'NO FRESH DATA'
    text(output, 'DRIVE LAB   /   STATIONARY BENCH ONLY', 12, 30, 0.63, ACCENT)
    text(output, f'{len(batch)}/{len(self.cameras)} feeds    {360 * mask[68].mean():.1f} deg    ' + info, 620, 30, 0.56, INK if times else GAP)
    text(output, 'Rear                 Left                             Front                             Right                  Rear', 12, 202, 0.52)
    for i, k in enumerate(sorted(self.cameras)):
      x = 10 + 282 * (i % 3)
      y = 216 + 134 * (i // 3)
      cv2.rectangle(output, (x, y), (x + 273, y + 128), (48, 45, 41), -1)
      if k in batch:
        h, w = frames[k].shape[:2]
        ratio = min(274 / w, 128 / h)
        sw = max(1, round(w * ratio))
        sh = max(1, round(h * ratio))
        left, top = x + (274 - sw) // 2, y + (128 - sh) // 2
        output[top : top + sh, left : left + sw] = cv2.resize(frames[k], (sw, sh), interpolation=cv2.INTER_AREA)
      else:
        text(output, 'NO FRESH FRAME', x + 53, y + 79, 0.52, GAP)
      cv2.rectangle(output, (x, y), (x + 153, y + 24), DARK, -1)
      text(output, k.name.replace('_', ' '), x + 6, y + 17, 0.48, ACCENT if k in batch else GAP)
    text(output, 'Host timestamps only. No vehicle link. Press Q to quit.', 10, 634, 0.43)
    text(output, 'Flat ground estimate / dark areas unobserved', 867, 634, 0.43)
    return output

  def offer(self, role, stamp, buf):
    self.window.accept(role, stamp, buf)

  def tick(self, now):
    if self.shown_at is not None and now - self.shown_at > self.window.expire:
      self.shown_at = None
      self.next_paint = now + 90_000_000
      return self.present(self.render({}))
    if now < self.next_paint:
      return True
    # Wait one alignment window for the other cameras before drawing the first set.
    if self.shown_at is None and any(self.window.pending.values()):
      oldest = min(q[0][0] for q in self.window.pending.values() if q)
      if 0 <= now - oldest < self.window.tolerance and not all(self.window.pending.values()):
        return True
    samples = self.window.take(now)
    if not samples:
      return self.present(None)
    self.shown_at = min(stamp for stamp, _ in samples.values())
    self.next_paint = now + 90_000_000
    return self.present(self.render(samples))

  def close(self):
    if self.own:
      cv2.destroyWindow(self.name)
