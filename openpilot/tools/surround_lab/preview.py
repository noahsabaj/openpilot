"""Stationary bench preview of isolated VisionIPC feeds with explicit freshness limits.

This tool has no road or vehicle interface. It is unsuitable as a driving display.
The timing rule uses host arrival, never assuming equal USB capture latency.
"""

from collections import deque
import contextlib
from dataclasses import dataclass, replace
from queue import Empty, Queue
import threading
import time

import cv2
import numpy as np

from . import depth
from .bev import FORWARD_ROLES, BevTracker, evaluate_sidecar
from .lens import undistort
from .rig import Projector, directions, ground, require
from .transport import from_nv12

INK = (228, 240, 244)
ACCENT = (194, 229, 95)
GAP = (114, 171, 255)
ALERT = (122, 138, 255)
AMBER = (128, 204, 255)
DARK = (22, 17, 12)
BIRD_SIZE = 402
BIRD_STEP_M = 0.055
ALERT_LABELS = {
  'front_conflict': 'FRONT',
  'blind_spot_left': 'BS-L',
  'blind_spot_right': 'BS-R',
  'rear_approach': 'REAR',
}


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


@dataclass(frozen=True)
class Observation:
  """Tracks from one finished detection pass. `epoch` counts outages before its frames arrived."""

  epoch: int
  stamp: int
  took: int
  tracks: list
  alerts: list


def local_pinhole(cam, box):
  """Pinhole camera with the same rays through the bottom and top center of this box.

  depth.estimate reads the lens only through those two rays, and its own inversion
  drifts at wide angles. None if the lens has no ray at either point.
  """
  x1, y1, x2, y2 = box
  mid = (x1 + x2) / 2
  rays = [undistort(cam, mid, y) for y in (y2, y1)]
  if None in rays or rays[0][1] <= rays[1][1]:
    return None
  (ub, vb), (ut, vt) = rays
  fx, fy = cam.K[0, 0], (y2 - y1) / (vb - vt)
  skew = -fx * (ub - ut) / (vb - vt)
  K = np.array([[fx, skew, mid - fx * ub - skew * vb], [0, fy, y2 - fy * vb], [0, 0, 1]])
  return replace(cam, K=K, lens='pinhole', coeffs=())


def lift(cameras, packets, *, min_score):
  found = []
  for role, packet in packets.items():
    for det in packet['detections']:
      cam = cameras[role]
      if cam.lens != 'pinhole':
        cam = local_pinhole(cam, det['box'])
      if cam is None:
        continue
      x1, _, x2, y2 = det['box']
      if y2 >= cam.height - 1:
        # depth.estimate drops a box cut off at the bottom edge, which is every car right beside a side camera.
        # The edge is as far as its contact with the ground can be. Marking the top as cut off too leaves out the size check.
        det = {**det, 'box': [x1, 0.0, x2, cam.height - 1.01]}
      found += depth.lift({role: cam}, {role.name: {'detections': [det]}}, min_score=min_score)
  return found


def text(im, message, x, y, scale=0.54, color=INK):
  cv2.putText(im, message, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


class Preview:
  name = 'Drive Lab / Bench only'

  def __init__(self, cameras, *, display=None, detector=None, bev_min_score=0.35, bev_min_hits=2, clock=time.monotonic_ns):
    self.cameras = cameras
    self.window = Window(cameras)
    self.project = Projector(cameras, directions(1280, 136), parallel=True)
    self.bird = Projector(cameras, ground(BIRD_SIZE, BIRD_STEP_M))
    self.detector = detector
    self.bev_min_score = float(bev_min_score)
    self.bev_min_hits = bev_min_hits
    self.clock = clock
    self.epoch = 0
    self.tracker = None  # Touched only by the detection thread.
    self.observation = None
    self.failure = None
    self.last_tracks = []
    self.last_alerts = []
    self.jobs = Queue(maxsize=1)
    self.worker = None
    self.shown_at = None
    self.present = self._screen if display is None else display
    self.next_paint = 0
    self.own = display is None
    if self.own:
      if hasattr(cv2, 'currentUIFramework'):
        require(bool(cv2.currentUIFramework()), 'a window-enabled OpenCV build is needed for --preview')
      cv2.namedWindow(self.name, cv2.WINDOW_NORMAL)
      cv2.resizeWindow(self.name, 1280, 640)
    if detector is not None:
      self.worker = threading.Thread(target=self._detect_newest, daemon=True)
      self.worker.start()

  def _offer_job(self, job):
    """Replace a waiting job, so the detector always takes the newest frames next."""
    with contextlib.suppress(Empty):
      self.jobs.get_nowait()
    self.jobs.put(job)

  def _detect_newest(self):
    try:
      while (job := self.jobs.get()) is not None:
        if job[0] == self.epoch:
          self._detect(*job)
    except Exception as exc:
      self.failure = exc

  def _detect(self, epoch, stamp, frames):
    last = self.observation
    fresh = last is None or last.epoch != epoch
    if not fresh and stamp <= last.stamp:
      return
    started = self.clock()
    packets = {role: {'detections': self.detector(im)} for role, im in frames.items()}
    objects = depth.fuse(lift(self.cameras, packets, min_score=self.bev_min_score))
    took = self.clock() - started
    # Tracks expire by missed passes, not by time, so they must not outlive an outage or a long gap.
    if fresh or stamp - last.stamp > max(2_000_000_000, 3 * last.took):
      self.tracker = BevTracker(min_hits=self.bev_min_hits, max_misses=3)
    tracks = self.tracker.step(stamp, objects)
    alerts = evaluate_sidecar(tracks, plan_xy=[[5.0, 0.0], [10.0, 0.0], [15.0, 0.0], [20.0, 0.0]])
    self.observation = Observation(epoch, stamp, took, tracks, alerts)

  def _current(self, now):
    """Last finished pass, unless an outage followed it or it is older than two passes plus the painting delays."""
    seen = self.observation
    if seen is None or seen.epoch != self.epoch or now - seen.stamp > 500_000_000 + 2 * seen.took:
      return None
    return seen

  def _draw_bev_hud(self, bview, tracks, alerts, age_ms):
    half = BIRD_SIZE / 2.0
    ppm = 1.0 / BIRD_STEP_M

    def to_px(x_m, y_m):
      return (int(round(half - y_m * ppm)), int(round(half - x_m * ppm)))

    # 5 m and 10 m range rings and ego forward chevron.
    for ring_m in (5.0, 10.0):
      cv2.circle(bview, (int(half), int(half)), int(round(ring_m * ppm)), (95, 115, 118), 1, cv2.LINE_AA)
    ego_pts = np.array([[int(half), int(half) - 12], [int(half) + 8, int(half) + 10], [int(half), int(half) + 5], [int(half) - 8, int(half) + 10]])
    cv2.fillConvexPoly(bview, ego_pts, ACCENT)

    # Advisory blind-spot and rear corridors.
    for sign in (1.0, -1.0):
      p1 = to_px(2.5, sign * 5.5)
      p2 = to_px(-8.0, sign * 1.6)
      cv2.rectangle(bview, (min(p1[0], p2[0]), min(p1[1], p2[1])), (max(p1[0], p2[0]), max(p1[1], p2[1])), (80, 115, 140), 1)
    r1, r2 = to_px(-1.0, 2.2), to_px(-10.5, -2.2)
    cv2.rectangle(bview, (min(r1[0], r2[0]), min(r1[1], r2[1])), (max(r1[0], r2[0]), max(r1[1], r2[1])), (80, 85, 150), 1)

    alert_ids = {a['track_id'] for a in alerts}
    confirmed = [tr for tr in tracks if tr.confirmed]
    for tr in confirmed:
      px, py = to_px(tr.x, tr.y)
      if not (4 <= px < BIRD_SIZE - 4 and 4 <= py < BIRD_SIZE - 26):
        continue
      nf = all(r not in FORWARD_ROLES for r in tr.roles)
      if tr.track_id in alert_ids:
        cv2.circle(bview, (px, py), 11, ALERT, 2, cv2.LINE_AA)
      elif nf:
        cv2.circle(bview, (px, py), 9, AMBER, 1, cv2.LINE_AA)
      col = ACCENT if tr.tag == 'vehicle' else AMBER
      cv2.circle(bview, (px, py), 5 if tr.tag == 'vehicle' else 4, col, -1, cv2.LINE_AA)
      text(bview, f'T{tr.track_id}{"*" if nf else ""}', min(px + 8, BIRD_SIZE - 42), max(py + 4, 14), 0.42, INK)

    kinds = sorted({ALERT_LABELS.get(a['kind'], a['kind']) for a in alerts})
    if age_ms is None:
      banner = 'BEV: no current detections'
    else:
      banner = f'BEV: {len(confirmed)} tracks, {age_ms:.0f} ms old: ' + (' / '.join(kinds) if kinds else 'Clear')
    cv2.rectangle(bview, (4, BIRD_SIZE - 26), (BIRD_SIZE - 4, BIRD_SIZE - 4), DARK, -1)
    text(bview, banner, 10, BIRD_SIZE - 10, 0.44, ALERT if kinds else GAP if age_ms is None else ACCENT)

  def _screen(self, img):
    if img is not None:
      cv2.imshow(self.name, img)
    return cv2.waitKey(1) & 255 not in (27, ord('q')) and cv2.getWindowProperty(self.name, cv2.WND_PROP_VISIBLE) >= 1

  def render(self, batch):
    frames = {k: from_nv12(buf, self.cameras[k].width, self.cameras[k].height) for k, (_, buf) in batch.items()}
    output = np.full((640, 1280, 3), DARK, dtype=np.uint8)
    pano, mask = self.project.render(frames)
    bview, _ = self.bird.render(frames)
    times = [ts for ts, _ in batch.values()]
    if self.worker is not None:
      self.check()
      seen = None
      if times:
        self._offer_job((self.epoch, max(times), frames))
        seen = self._current(max(times))
      else:
        self.epoch += 1
      self.last_tracks = seen.tracks if seen else []
      self.last_alerts = seen.alerts if seen else []
      self._draw_bev_hud(bview, self.last_tracks, self.last_alerts, (max(times) - seen.stamp) / 1e6 if seen else None)
    output[47:183] = pano
    output[214:616, 868:1270] = bview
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

  def check(self):
    if self.failure is not None:
      raise RuntimeError('live detection stopped') from self.failure

  def tick(self, now):
    expired = self.shown_at is not None and now - self.shown_at > self.window.expire
    if now < self.next_paint and not expired:
      return True
    # Wait one alignment window for the other cameras before drawing the first set.
    if self.shown_at is None and any(self.window.pending.values()):
      oldest = min(q[0][0] for q in self.window.pending.values() if q)
      if 0 <= now - oldest < self.window.tolerance and not all(self.window.pending.values()):
        return True
    samples = self.window.take(now)
    if not samples and not expired:
      return self.present(None)
    # An expired picture is an outage only when no newer frames can replace it.
    self.shown_at = min((stamp for stamp, _ in samples.values()), default=None)
    self.next_paint = now + 90_000_000
    return self.present(self.render(samples))

  def close(self):
    if self.worker is not None:
      self._offer_job(None)
      self.worker.join(timeout=5)
    if self.own:
      cv2.destroyWindow(self.name)
