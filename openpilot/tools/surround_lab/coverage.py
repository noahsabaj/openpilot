"""Measure angular and flat-ground availability. A valid ray does not imply line of sight."""

import argparse
import json
from pathlib import Path
import numpy as np
from .lens import load_rig
from .rig import Projector, directions, ground, require


def runs(mask):
  """Return half-open intervals along the sampled horizon."""
  b = np.r_[0, np.asarray(mask, dtype='i1'), 0]
  return np.flatnonzero(np.diff(b)).reshape(-1, 2).tolist()


def coverage(cameras, width=3072, side=800, pitch=0.03):
  require(width >= 4 and side >= 2 and pitch > 0, 'invalid resolution')
  # The paired middle rows of the stitched projection sample either side of the horizon.
  sky = Projector(cameras, directions(width, 2), parallel=True)
  pavement = Projector(cameras, ground(side, pitch))
  horizon = {k: v[1] for k, v in sky.valid.items()}
  all_seen = np.logical_or.reduce(list(horizon.values()))
  ground_seen = np.logical_or.reduce(list(pavement.valid.values()))
  payload = {
    'horizon_width': width,
    'visible_deg': 360.0 * float(all_seen.mean()),
    'square_side_m': side * pitch,
    'ground_fraction': float(ground_seen.mean()),
    'cameras': {},
  }
  for role, view in cameras.items():
    still = np.zeros_like(all_seen)
    flat = np.zeros_like(ground_seen)
    for other in cameras:
      if other != role:
        still |= horizon[other]
        flat |= pavement.valid[other]
    x, y, _ = view.vehicle_from_camera[:, 2]
    payload['cameras'][role.name] = {
      'id': int(role),
      'bearing_deg': float(np.rad2deg(np.arctan2(-y, x)) % 360),
      'present': runs(horizon[role]),
      'unique': runs(all_seen & ~still),
      'remaining_deg': 360.0 * float(still.mean()),
      'remaining_ground_fraction': float(flat.mean()),
      'lost_ground_m2': float((ground_seen & ~flat).sum() * pitch**2),
    }
  return payload


if __name__ == '__main__':
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument('manifest', type=Path)
  p.add_argument('output', type=Path)
  a = p.parse_args()
  a.output.write_text(json.dumps(coverage(load_rig(a.manifest)), indent=2) + '\n')
