"""Inspect Scarab and Springbok internal lead, brake/meta, and plan heads on selected stop cases.

Reads only verified local ONNX models and sealed 41-frame inputs. Never modifies receipts or scores.
"""

import json
import os
from pathlib import Path

import numpy as np

from openpilot.selfdrive.modeld.constants import Meta, ModelConstants as C
from openpilot.selfdrive.modeld.parse_model_outputs import Parser
from openpilot.tools.trajectory_lab.compare import HORIZONS, session

ADV = Path(__file__).resolve().parents[1]
OUT = ADV / '../../outputs/Drive-Lab/results'

SLICES = {
  'lane_lines': slice(0, 528),
  'lane_lines_prob': slice(528, 536),
  'road_edges': slice(536, 800),
  'meta': slice(800, 855),
  'desire_pred': slice(855, 887),
  'pose': slice(887, 899),
  'wide_from_device_euler': slice(899, 905),
  'road_transform': slice(905, 917),
  'plan': slice(917, 1907),
  'lead': slice(1907, 2051),
  'lead_prob': slice(2051, 2054),
  'desire_state': slice(2054, 2062),
  'action': slice(2062, 2066),
}


def inspect_case(net, pairs):
  feed = {v.name: np.zeros(v.shape, np.float32 if v.type == 'tensor(float)' else np.uint8) for v in net.get_inputs()}
  feed['traffic_convention'][0, 0] = 1.0
  feed['action_t'][:] = (0.5, 0.525)
  names = [v.name for v in net.get_outputs()]
  for i in range(len(pairs)):
    feed['new_img'] = pairs[i]
    out = net.run(None, feed)
    for n, v in zip(names, out, strict=True):
      if n.startswith('next_'):
        feed[n[5:]] = v
  vec = out[names.index('outputs')]
  raw = {k: vec[:, sl].copy() for k, sl in SLICES.items()}
  parsed = Parser().parse_outputs(raw)
  lead0 = parsed['lead'][0, 0, 0]  # t_offset=0, lead_t=0: [x, y, v, a]
  lead_std0 = parsed['lead_stds'][0, 0, 0]
  plan = parsed['plan'][0]  # (33, 15)
  plan_xy = np.column_stack([np.interp(HORIZONS, C.T_IDXS, c) for c in plan[:, :2].T])
  plan_v0 = float(np.linalg.norm(plan[0, 3:5]))
  plan_v5 = float(np.interp(5.0, C.T_IDXS, np.linalg.norm(plan[:, 3:5], axis=1)))
  plan_a0 = float(plan[0, 6])
  plan_a_min = float(np.min(plan[:, 6]))
  meta = parsed['meta'][0]
  return {
    'lead_prob_t0_t2_t4': [round(float(x), 4) for x in parsed['lead_prob'][0]],
    'lead_t0_xyva': [round(float(x), 3) for x in lead0],
    'lead_t0_std_xyva': [round(float(x), 3) for x in lead_std0],
    'lead_t0_traj_x': [round(float(parsed['lead'][0, 0, j, 0]), 2) for j in range(6)],
    'lead_t0_traj_v': [round(float(parsed['lead'][0, 0, j, 2]), 2) for j in range(6)],
    'plan_v0_mps': round(plan_v0, 3),
    'plan_v5_mps': round(plan_v5, 3),
    'plan_a0_mps2': round(plan_a0, 3),
    'plan_a_min_mps2': round(plan_a_min, 3),
    'plan_x5_m': round(float(plan_xy[4, 0]), 2),
    'plan_last_step_m': round(float(np.linalg.norm(plan_xy[4] - plan_xy[3])), 2),
    'meta_engaged_prob': round(float(meta[Meta.ENGAGED][0]), 4),
    'meta_brake_press_0_2_4': [round(float(x), 4) for x in meta[Meta.BRAKE_PRESS][:3]],
    'meta_hard_brake_3_2_4': [round(float(x), 4) for x in meta[Meta.HARD_BRAKE_3][:2]],
    'meta_hard_brake_5_2_4': [round(float(x), 4) for x in meta[Meta.HARD_BRAKE_5][:2]],
    'meta_brake_disengage_2_4': [round(float(x), 4) for x in meta[Meta.BRAKE_DISENGAGE][:2]],
  }


def main():
  weights = Path(os.environ['MODELS'])
  e_trajs = {t['case']: t for t in json.loads((ADV / 'study/results/trajectories.json').read_text())}
  s_trajs = {t['case']: t for t in json.loads((ADV / 'study/signals/results/trajectories.json').read_text())}
  meta_all = {**e_trajs, **s_trajs}

  specs = [
    ('S08', ADV / 'study/signals/task/sealed/S08.npy'),
    ('S15', ADV / 'study/signals/task/sealed/S15.npy'),
    ('S17', ADV / 'study/signals/task/sealed/S17.npy'),
    ('E12', ADV / 'study/task/sealed/E12.npy'),
    ('S01', ADV / 'study/signals/task/sealed/S01.npy'),
    ('S24', ADV / 'study/signals/task/sealed/S24.npy'),
    ('S26', ADV / 'study/signals/task/sealed/S26.npy'),
    ('E02', ADV / 'study/task/sealed/E02.npy'),
  ]
  springbok_cases = {'S08', 'S15', 'E12', 'S26'}

  report = {'cases': {}}
  for case_id, _ in specs:
    t = meta_all[case_id]
    obs = np.asarray(t['observed'])
    report['cases'][case_id] = {
      'obs_x5_m': round(float(obs[4, 0]), 2),
      'gt_lead': t.get('lead'),
      'visual': t.get('visual'),
      'models': {},
    }

  for model_name in ('Scarab', 'Springbok'):
    net = session(weights, model_name, threads=6)
    for case_id, path in specs:
      if model_name == 'Springbok' and case_id not in springbok_cases:
        continue
      pairs = np.load(path, allow_pickle=False, mmap_mode='r')
      report['cases'][case_id]['models'][model_name] = inspect_case(net, pairs)
      print(f'{model_name:9s} {case_id}: {report["cases"][case_id]["models"][model_name]}', flush=True)
    del net

  OUT.mkdir(parents=True, exist_ok=True)
  (OUT / 'internal-heads-audit.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
  main()
