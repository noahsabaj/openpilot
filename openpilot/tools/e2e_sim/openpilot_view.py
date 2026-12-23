"""The two images the stock openpilot model takes, from one simulated camera.

openpilot warps its road cameras into two fixed 512x256 pinhole views (common/transformations/model.py). Both
look straight ahead, with the horizon off the middle row. `medmodel` has a focal length of 910 px, and
`sbigmodel` has 455 px and sees twice as wide. One 1024x512 render at 910 px holds both. The wide input is
that render halved, and the narrow input is a crop of it.
"""

from __future__ import annotations

import cv2
import numpy as np

from openpilot.common.transformations.model import bigmodel_intrinsics
from openpilot.tools.surround_lab.rig import View

from .camera_rig import rgb_to_openpilot_yuv6
from .sensors import FixedRig

SIZE = (1024, 512)
CAMERA_HEIGHT_M = 1.22  # above the road, which is where openpilot is mounted


class OpenpilotRig(FixedRig):
  """One forward camera with openpilot's geometry, captured on every tick because the model runs at 20 Hz."""

  def __init__(self, spec):
    super().__init__(spec, size=SIZE, ring=False, stride=1)
    self.pair_yuv6 = None

  def mount(self, engine, ego):
    super().mount(engine, ego)
    sensor = self._sensors[View.FRONT]
    lens = sensor.get_lens()
    lens.setFilmSize(*SIZE)
    lens.setFocalLength(bigmodel_intrinsics[0, 0])
    lens.setFilmOffset(0.0, bigmodel_intrinsics[1, 2] - SIZE[1] / 2)
    # ego.origin is half the car's height above the road.
    sensor.track(ego.origin, (0.0, 0.0, CAMERA_HEIGHT_M - ego.HEIGHT / 2), (0.0, 0.0, 0.0))
    self.cameras = {}  # calibrations are for perception, which this rig does not have
    engine.graphicsEngine.renderFrame()
    engine.graphicsEngine.renderFrame()

  def capture(self, step):
    rgb = super().capture(step)
    top = SIZE[1] // 2
    narrow = rgb[top:, SIZE[0] // 4 : 3 * SIZE[0] // 4]
    wide = cv2.resize(rgb, (SIZE[0] // 2, SIZE[1] // 2), interpolation=cv2.INTER_AREA)
    self.pair_yuv6 = np.stack([rgb_to_openpilot_yuv6(narrow), rgb_to_openpilot_yuv6(wide)])
    return rgb
