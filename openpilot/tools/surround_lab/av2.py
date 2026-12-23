"""Convert a locally held Argoverse 2 sensor clip to a camera rig manifest."""

import argparse
import json
from pathlib import Path
import numpy as np
from .rig import require

AV_NAMES = {
  'ring_front_center': 'FRONT',
  'ring_front_left': 'FRONT_LEFT',
  'ring_front_right': 'FRONT_RIGHT',
  'ring_rear_left': 'REAR_LEFT',
  'ring_rear_right': 'REAR_RIGHT',
  'ring_side_left': 'LEFT',
  'ring_side_right': 'RIGHT',
}
# Height of the road in the AV2 vehicle frame, whose origin is above it. depth_bench.py holds the same value and is locked.
# Estimated from vehicle bottoms on the development logs, which include the E/conflict clips.
AV2_GROUND_Z = -0.34


def prepare(root, output):
  import pyarrow.feather as ft
  from scipy.spatial.transform import Rotation

  cal = root / 'calibration'

  def records(file):
    return {d['sensor_name']: d for d in ft.read_table(cal / file).to_pylist()}

  intr = records('intrinsics.feather')
  poses = records('egovehicle_SE3_sensor.feather')
  rig = {'schema': 1, 'coordinate_system': 'forward-left-up', 'time_unit': 'ns', 'cameras': []}
  for name, role in AV_NAMES.items():
    k = intr[name]
    p = poses[name]
    R = Rotation.from_quat([p['qx'], p['qy'], p['qz'], p['qw']]).as_matrix()
    center = [p['tx_m'], p['ty_m'], p['tz_m']]
    sw, sh = k['width_px'], k['height_px']
    width, height = (582, 768) if sh > sw else (768, 582)
    # Argoverse 2 supplies undistorted views. Do not apply the physical lens model twice.
    K = np.array([[k['fx_px'], 0, k['cx_px']], [0, k['fy_px'], k['cy_px']], [0, 0, 1.0]])
    scale = np.diag([width / sw, height / sh, 1.0])
    scale[:2, 2] = (np.diag(scale)[:2] - 1) * 0.5
    folder = Path('sensors/cameras') / name
    files = sorted((root / folder).glob('*.jpg'))
    require(len(files) > 0, 'missing public data')
    rig['cameras'].append(
      {
        'role': role,
        'width': width,
        'height': height,
        'source_size': [sw, sh],
        'K': (scale @ K).tolist(),
        'vehicle_from_camera': R.tolist(),
        'center': center,
        'lens': 'pinhole',
        'directory': folder.as_posix(),
      }
    )
  output.write_text(json.dumps(rig, indent=2) + '\n')


if __name__ == '__main__':
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument('root', type=Path)
  p.add_argument('manifest', type=Path)
  a = p.parse_args()
  prepare(a.root, a.manifest)
