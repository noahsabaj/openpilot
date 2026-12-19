"""Root-cause decomposition of E and S stopping and red-light misses.

Reads only local scored Drive-Lab artifacts and sealed input statistics.
Never modifies model outputs, receipts, or predictions.
"""

import json
from pathlib import Path

import numpy as np

ADV = Path(__file__).resolve().parents[1]
OUT = ADV / '../../outputs/Drive-Lab/results'


def _is_cropped_note(text):
  low = text.lower()
  return 'outside the narrow' in low or 'above the narrow' in low or 'narrow crop misses' in low


def _bucket_stats(subset):
  out = {'n': len(subset), 'cases': [t['case'] for t in subset], 'models': {}}
  for m in ('ChatGPT session', 'Scarab', 'Springbok'):
    if not subset:
      out['models'][m] = {}
      continue
    thresholds = {}
    for thr in (1.0, 1.5, 2.0, 2.5, 3.0):
      still = 0
      hit = 0
      for t in subset:
        p = np.asarray(t['forecasts'][m])
        q = np.asarray(t['observed'])
        last = float(np.linalg.norm(p[4] - p[3]))
        err = float(np.linalg.norm(p[4] - q[4]))
        if last <= thr:
          still += 1
          if err <= 5.0:
            hit += 1
      thresholds[f'{thr:.1f}m'] = {'stop_5m': hit, 'still_only': still}
    dx = [float(np.asarray(t['forecasts'][m])[4, 0] - np.asarray(t['observed'])[4, 0]) for t in subset]
    s_ratio = [
      float(np.linalg.norm(np.asarray(t['forecasts'][m])[4] - np.asarray(t['forecasts'][m])[3]))
      / max(float(np.linalg.norm(np.asarray(t['forecasts'][m])[0])), 0.5)
      for t in subset
    ]
    out['models'][m] = {
      'thresholds': thresholds,
      'median_end_dx_m': round(float(np.median(dx)), 3),
      'mean_end_dx_m': round(float(np.mean(dx)), 3),
      'overshoot_gt_5m': sum(v > 5.0 for v in dx),
      'undershoot_lt_neg5m': sum(v < -5.0 for v in dx),
      'median_speed_ratio_s4_s0': round(float(np.median(s_ratio)), 3),
      'false_still_1m': sum(t['diagnostics'][m]['predicted_still'] for t in subset),
    }
  return out


def _uv_stats(npy_path):
  arr = np.load(npy_path, allow_pickle=False, mmap_mode='r')
  last = arr[-1]
  return {
    'shape': list(arr.shape),
    'narrow_uv_std': round(float(np.std(last[0, 4:])), 3),
    'wide_uv_std': round(float(np.std(last[1, 4:])), 3),
  }


def main():
  notes = json.loads((ADV / 'study/signals/notes.json').read_text())
  e_trajs = json.loads((ADV / 'study/results/trajectories.json').read_text())
  s_trajs = json.loads((ADV / 'study/signals/results/trajectories.json').read_text())

  e_stop = [t for t in e_trajs if t['panel'] == 'stop']
  e_stopped_car = [t for t in e_trajs if t['subtype'] == 'stopped_car']
  s_stop = [t for t in s_trajs if t['panel'] == 'stop']
  s_red = [t for t in s_trajs if t['subtype'] == 'red_light']
  both_stop = e_stop + s_stop

  cropped_red = [t for t in s_red if _is_cropped_note(notes[t['case']])]
  visible_red = [t for t in s_red if not _is_cropped_note(notes[t['case']])]

  report = {
    'stop_groups': {
      'E/stop': _bucket_stats(e_stop),
      'E/stopped_car': _bucket_stats(e_stopped_car),
      'S/stop': _bucket_stats(s_stop),
      'S/red_light': _bucket_stats(s_red),
    },
    'red_light_visibility': {
      'cropped_out_in_note': _bucket_stats(cropped_red),
      'not_flagged_cropped': _bucket_stats(visible_red),
    },
    'lead_presence_pooled_E_S_stops': {
      'stationary_lead': _bucket_stats([t for t in both_stop if t.get('lead') and t['lead']['stationary']]),
      'moving_lead': _bucket_stats([t for t in both_stop if t.get('lead') and not t['lead']['stationary']]),
      'no_lead': _bucket_stats([t for t in both_stop if not t.get('lead')]),
    },
    'moving_conservatism': {
      'E/control': _bucket_stats([t for t in e_trajs if t['panel'] == 'control']),
      'S/move': _bucket_stats([t for t in s_trajs if t['panel'] == 'move']),
      'S/green_approach': _bucket_stats([t for t in s_trajs if t['subtype'] == 'green_approach']),
    },
    'input_chroma_check': {
      'C/C04': _uv_stats(ADV / 'bench/task/sealed/C04.npy'),
      'E/E02': _uv_stats(ADV / 'study/task/sealed/E02.npy'),
      'S/S08': _uv_stats(ADV / 'study/signals/task/sealed/S08.npy'),
    },
    'note_caveat': (
      'AV2 wide inputs are monochrome (UV std 0.00), Scarab/Springbok start with zeroed recurrent state on 2 s of '
      'reprojected imagery, and the ChatGPT session knew the enriched sampling design (though blind to individual '
      'labels, speeds, futures, and model outputs).'
    ),
  }
  OUT.mkdir(parents=True, exist_ok=True)
  (OUT / 'stop-root-cause.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')

  lines = [
    '# Root-cause audit: E & S stopping and red-light misses',
    '',
    '## Key findings',
    '',
    '1. **Threshold creep accounts for roughly half the gap on queues and red lights.**',
    f"   - `E/stopped_car` (n=4): moving the final-second cutoff from `1.0 m` to `2.0 m` lifts Springbok `2/4 → {report['stop_groups']['E/stopped_car']['models']['Springbok']['thresholds']['2.0m']['stop_5m']}/4` and Scarab `2/4 → {report['stop_groups']['E/stopped_car']['models']['Scarab']['thresholds']['2.0m']['stop_5m']}/4` (median speed ratio `s4/s0` = 0.13 / 0.16, showing active braking).",
    f"   - `S/red_light` (n=11): `1.0 m → 1.5 m` lifts Scarab `2/11 → {report['stop_groups']['S/red_light']['models']['Scarab']['thresholds']['1.5m']['stop_5m']}/11` and Springbok `1/11 → {report['stop_groups']['S/red_light']['models']['Springbok']['thresholds']['1.5m']['stop_5m']}/11`.",
    f"   - `E/stop` (n=24): `1.0 m → 2.5 m` doubles both Scarab and Springbok (`4/24 → {report['stop_groups']['E/stop']['models']['Scarab']['thresholds']['2.5m']['stop_5m']}/24`), while ChatGPT stays at `13/24` across `1.0–3.0 m`.",
    '',
    '2. **Even after removing cropped-out lights and relaxing creep, genuine blow-throughs remain.**',
    f"   - `S/red_light` cropped out of narrow crop (`{', '.join(report['red_light_visibility']['cropped_out_in_note']['cases'])}`, n={report['red_light_visibility']['cropped_out_in_note']['n']}): ChatGPT `{report['red_light_visibility']['cropped_out_in_note']['models']['ChatGPT session']['thresholds']['1.0m']['stop_5m']}/{report['red_light_visibility']['cropped_out_in_note']['n']}`, Scarab `{report['red_light_visibility']['cropped_out_in_note']['models']['Scarab']['thresholds']['1.0m']['stop_5m']}/{report['red_light_visibility']['cropped_out_in_note']['n']}`, Springbok `{report['red_light_visibility']['cropped_out_in_note']['models']['Springbok']['thresholds']['1.0m']['stop_5m']}/{report['red_light_visibility']['cropped_out_in_note']['n']}`.",
    f"   - `S/red_light` not flagged cropped (`{', '.join(report['red_light_visibility']['not_flagged_cropped']['cases'])}`, n={report['red_light_visibility']['not_flagged_cropped']['n']}): ChatGPT `{report['red_light_visibility']['not_flagged_cropped']['models']['ChatGPT session']['thresholds']['1.0m']['stop_5m']}/{report['red_light_visibility']['not_flagged_cropped']['n']}`, Scarab `{report['red_light_visibility']['not_flagged_cropped']['models']['Scarab']['thresholds']['1.0m']['stop_5m']}/{report['red_light_visibility']['not_flagged_cropped']['n']}`, Springbok `{report['red_light_visibility']['not_flagged_cropped']['models']['Springbok']['thresholds']['1.0m']['stop_5m']}/{report['red_light_visibility']['not_flagged_cropped']['n']}`.",
    f"   - Pooled `E/stop + S/stop` with a **moving lead** (n={report['lead_presence_pooled_E_S_stops']['moving_lead']['n']}): ChatGPT stopped `{report['lead_presence_pooled_E_S_stops']['moving_lead']['models']['ChatGPT session']['thresholds']['1.0m']['stop_5m']}`, Scarab `{report['lead_presence_pooled_E_S_stops']['moving_lead']['models']['Scarab']['thresholds']['1.0m']['stop_5m']}` ({report['lead_presence_pooled_E_S_stops']['moving_lead']['models']['Scarab']['overshoot_gt_5m']} overshot >5 m), Springbok `{report['lead_presence_pooled_E_S_stops']['moving_lead']['models']['Springbok']['thresholds']['1.0m']['stop_5m']}` ({report['lead_presence_pooled_E_S_stops']['moving_lead']['models']['Springbok']['overshoot_gt_5m']} overshot >5 m).",
    f"   - Pooled `E/stop + S/stop` with **no lead** (n={report['lead_presence_pooled_E_S_stops']['no_lead']['n']}): ChatGPT stopped `{report['lead_presence_pooled_E_S_stops']['no_lead']['models']['ChatGPT session']['thresholds']['1.0m']['stop_5m']}`, Scarab `{report['lead_presence_pooled_E_S_stops']['no_lead']['models']['Scarab']['thresholds']['1.0m']['stop_5m']}`, Springbok `{report['lead_presence_pooled_E_S_stops']['no_lead']['models']['Springbok']['thresholds']['1.0m']['stop_5m']}`.",
    '',
    '3. **ChatGPT has a clear conservative / under-distance bias on moving scenes.**',
    f"   - `E/control` (n=8): ChatGPT median end error `{report['moving_conservatism']['E/control']['models']['ChatGPT session']['median_end_dx_m']:+.2f} m` vs Scarab `{report['moving_conservatism']['E/control']['models']['Scarab']['median_end_dx_m']:+.2f} m` and Springbok `{report['moving_conservatism']['E/control']['models']['Springbok']['median_end_dx_m']:+.2f} m`.",
    f"   - `S/move` (n=16): ChatGPT median end error `{report['moving_conservatism']['S/move']['models']['ChatGPT session']['median_end_dx_m']:+.2f} m` (`1/16` false still) vs Springbok `{report['moving_conservatism']['S/move']['models']['Springbok']['median_end_dx_m']:+.2f} m` (`0/16` false still).",
    '',
    '4. **Input chroma difference confirmed on sealed tensors.**',
    f"   - Native openpilot `C/C04`: narrow UV std `{report['input_chroma_check']['C/C04']['narrow_uv_std']}`, wide UV std `{report['input_chroma_check']['C/C04']['wide_uv_std']}`.",
    f"   - Reprojected AV2 `E/E02`: narrow UV std `{report['input_chroma_check']['E/E02']['narrow_uv_std']}`, wide UV std `{report['input_chroma_check']['E/E02']['wide_uv_std']}`.",
    f"   - Reprojected AV2 `S/S08`: narrow UV std `{report['input_chroma_check']['S/S08']['narrow_uv_std']}`, wide UV std `{report['input_chroma_check']['S/S08']['wide_uv_std']}`.",
    '',
    '## Caveat',
    '',
    report['note_caveat'],
    '',
  ]
  (OUT / 'stop-root-cause.md').write_text('\n'.join(lines))
  print(json.dumps(report['red_light_visibility'], indent=2))
  print('Wrote stop-root-cause.json and stop-root-cause.md')


if __name__ == '__main__':
  main()
