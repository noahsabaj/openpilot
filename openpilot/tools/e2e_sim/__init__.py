"""Closed-loop 20 Hz urban end-to-end autopilot benchmark in MetaDrive 0.5.0.

Desktop simulation only — zero hardware connection or real-vehicle actuation.
"""

from .camera_rig import SimBEVBridge, extract_upper_fov_rgb, rgb_to_openpilot_yuv6
from .metrics import summarize_results
from .scenarios import ScenarioSpec, UrbanWorldWrapper, build_eval25

__all__ = [
  'ScenarioSpec',
  'SimBEVBridge',
  'UrbanWorldWrapper',
  'build_eval25',
  'extract_upper_fov_rgb',
  'rgb_to_openpilot_yuv6',
  'summarize_results',
]
