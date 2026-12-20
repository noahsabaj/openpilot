"""Render each fixed camera on exactly the ticks consumed by its client.

The planner reads the front view at 20 Hz. The six other views are read only by
the synchronized 5 Hz detector. Their offscreen render targets can be inactive
on intermediate ticks with no camera read. Dynamics continue at 20 Hz.
"""

from openpilot.tools.e2e_sim.sensors import FixedRig
from openpilot.tools.surround_lab.rig import View, require


class ExposureRig(FixedRig):
    def mount(self, engine, ego):
        super().mount(engine, ego)
        self.auxiliary = []
        for role, sensor in self._sensors.items():
            if role != View.FRONT:
                self.auxiliary.extend([sensor.buffer, *sensor.manager.buffers])
        self.render_enabled = True

    def capture(self, step):
        require(self.render_enabled == (step % self.stride == 0), "inconsistent exposure schedule")
        wide = super().capture(step)
        enabled = (step + 1) % self.stride == 0
        if enabled != self.render_enabled:
            for buffer in self.auxiliary:
                buffer.setActive(enabled)
            self.render_enabled = enabled
        return wide
