"""Bundle offline follow-up research reports into Drive-Lab `research.js` without touching sealed receipts."""

import json
from pathlib import Path

D = Path('../../outputs/Drive-Lab')
R = D / 'results'


def load_if(path: Path):
  return json.loads(path.read_text()) if path.is_file() else None


def main():
  stop_rc = load_if(R / 'stop-root-cause.json')
  heads = load_if(R / 'internal-heads-audit.json')
  hybrid = load_if(R / 'hybrid-125-report.json')
  intent = load_if(R / 'structured-intent-report.json')
  probe = load_if(R / 'probe-report.json')
  conflict_bev = load_if(R / 'surround/conflict-bev-report.json')
  student_v2 = load_if(R / 'student-v2-report.json')
  fusion = load_if(R / 'fusion-ablation-report.json')
  bev_gov = load_if(R / 'surround/bev-governor-report.json')
  closed_sim = load_if(R / 'sim/closed-loop-report.json')
  dagger_sim = load_if(R / 'sim/dagger-progression.json')
  forester_long = load_if(R / 'forester/longitudinal-study.json')
  forester_audit = load_if(R / 'forester/public-audit-report.json')
  e2e_offline = load_if(R / 'e2e-offline-report.json')
  shadow = load_if(R / 'shadow/shadow-report.json')

  payload = {'reports': []}

  if stop_rc or heads:
    payload['stopAudit'] = {
      'hasStopRootCause': stop_rc is not None,
      'hasHeadsAudit': heads is not None,
      'headsCases': {
        cid: {
          'obs_x5_m': c['obs_x5_m'],
          'scarab': c['models'].get('Scarab'),
          'springbok': c['models'].get('Springbok'),
        }
        for cid, c in (heads or {}).get('cases', {}).items()
      },
    }
    if stop_rc:
      payload['reports'].append({'title': 'Stop & red-light root cause', 'md': 'results/stop-root-cause.md', 'json': 'results/stop-root-cause.json'})
    if heads:
      payload['reports'].append({'title': 'Internal ONNX heads audit', 'md': 'results/internal-heads-audit.md', 'json': 'results/internal-heads-audit.json'})

  if probe:
    payload['probe'] = {
      'dataset': probe['dataset'],
      'best_probe_by_dev': probe['best_probe_by_dev'],
      'probes': {
        k: {
          'dev_stop_auc': v['dev_stop_auc'],
          'dev_decel_mae': v['dev_decel_mae'],
          'test_auc': v['test_auc'],
          'dev_policy': v['dev_policy'],
        }
        for k, v in probe['probes'].items()
      },
      'depart_probe': probe['depart_probe'],
      'highlights': {
        'C/fixed': probe['frozen_eval']['C']['fixed'],
        'E/stop': probe['frozen_eval']['E']['stop'],
        'E/depart': probe['frozen_eval']['E']['depart'],
        'E/conflict': probe['frozen_eval']['E']['conflict'],
        'S/stop': probe['frozen_eval']['S']['stop'],
        'S/red_light': probe['frozen_eval']['S']['red_light'],
        'S/move': probe['frozen_eval']['S']['move'],
      },
    }
    payload['reports'].append({'title': 'Frozen-Scarab stop/decel probe', 'md': 'results/probe-report.md', 'json': 'results/probe-report.json'})

  if hybrid:
    payload['hybridCoord'] = {
      'total_cases': hybrid['total_cases'],
      'highlights_1_5': {
        'E/stop': hybrid['studies']['E']['decel_sensitivity']['1.5']['stop'],
        'E/stopped_car': hybrid['studies']['E']['decel_sensitivity']['1.5']['stopped_car'],
        'S/stop': hybrid['studies']['S']['decel_sensitivity']['1.5']['stop'],
        'S/red_light': hybrid['studies']['S']['decel_sensitivity']['1.5']['red_light'],
      },
    }
    payload['reports'].append({'title': '125-case 4-way & coordinate hybrid', 'md': 'results/hybrid-125-report.md', 'json': 'results/hybrid-125-report.json'})

  if intent:
    payload['structuredIntent'] = {
      'total_cases': intent['total_cases'],
      'intent_confusion': intent['intent_confusion'],
      'highlights': {
        'C/fixed': intent['studies']['C']['fixed'],
        'E/stop': intent['studies']['E']['stop'],
        'E/depart': intent['studies']['E']['depart'],
        'E/green_light': intent['studies']['E']['green_light'],
        'E/conflict': intent['studies']['E']['conflict'],
        'E/control': intent['studies']['E']['control'],
        'S/stop': intent['studies']['S']['stop'],
        'S/red_light': intent['studies']['S']['red_light'],
        'S/move': intent['studies']['S']['move'],
      },
    }
    payload['reports'].append({'title': 'Structured blind VLM intent hybrid', 'md': 'results/structured-intent-report.md', 'json': 'results/structured-intent-report.json'})

  if conflict_bev:
    payload['conflictBev'] = {
      'cases_count': conflict_bev['cases_count'],
      'pooled': conflict_bev['pooled'],
      'cases': [
        {
          'case': c['case'],
          'scarab_pass': c['scarab_pass'],
          'springbok_pass': c['springbok_pass'],
          'conflict_actors': c['conflict_actors'],
          'first_center': c['layouts']['center']['conflict_first_rel_s'],
          'first_fwd3': c['layouts']['forward_three']['conflict_first_rel_s'],
          'first_all7': c['layouts']['all_seven']['conflict_first_rel_s'],
          'roles_all7': c['layouts']['all_seven']['conflict_roles'],
          't0_scarab_alerts': sorted({a['kind'] + ('*' if a['non_forward_only'] else '') for a in c['layouts']['all_seven']['t0_scarab_alerts']}),
        }
        for c in conflict_bev['cases']
      ],
    }
    payload['reports'].append({'title': '360° BEV sidecar on E/conflict', 'md': 'results/surround/conflict-bev-report.md', 'json': 'results/surround/conflict-bev-report.json'})

  if student_v2:
    payload['studentV2'] = {
      'dataset_v2': student_v2['dataset_v2'],
      'dataset_sp': student_v2['dataset_sp'],
      'part_1a_probes': {
        k: {
          'dim': v['dim'],
          'dev_stop_auc': v['dev_stop_auc'],
          'dev_decel_mae': v['dev_decel_mae'],
          'test_auc': v['test_auc'],
        }
        for k, v in student_v2['part_1a_probes'].items()
      },
      'part_1b_students': {
        k: {
          'params': v['params'],
          'cpu_latency_ms': v['cpu_latency_ms'],
          'dev_stop_auc': v['dev_stop_auc'],
          'dev_decel_mae': v['dev_decel_mae'],
          'test_auc': v['test_auc'],
        }
        for k, v in student_v2['part_1b_students'].items()
      },
      'highlights': {
        'C/fixed': student_v2['frozen_eval']['C']['fixed'],
        'E/stop': student_v2['frozen_eval']['E']['stop'],
        'E/depart': student_v2['frozen_eval']['E']['depart'],
        'S/stop': student_v2['frozen_eval']['S']['stop'],
        'S/red_light': student_v2['frozen_eval']['S']['red_light'],
        'S/move': student_v2['frozen_eval']['S']['move'],
      },
    }
    payload['reports'].append({'title': 'Springbok vs Scarab & 20 Hz RGB student', 'md': 'results/student-v2-report.md', 'json': 'results/student-v2-report.json'})

  if fusion:
    payload['fusionAblation'] = {
      'total_cases': fusion['total_cases'],
      'highlights': {
        'C/fixed': fusion['studies']['C']['fixed'],
        'E/stop': fusion['studies']['E']['stop'],
        'E/stopped_car': fusion['studies']['E']['stopped_car'],
        'E/depart': fusion['studies']['E']['depart'],
        'E/conflict': fusion['studies']['E']['conflict'],
        'E/control': fusion['studies']['E']['control'],
        'S/stop': fusion['studies']['S']['stop'],
        'S/red_light': fusion['studies']['S']['red_light'],
      },
    }
    payload['reports'].append({'title': 'Probe + VLM agreement fusion', 'md': 'results/fusion-ablation-report.md', 'json': 'results/fusion-ablation-report.json'})

  if bev_gov:
    payload['bevGovernor'] = {
      'cases_count': bev_gov['cases_count'],
      'groups': bev_gov['groups'],
    }
    payload['reports'].append({'title': 'Zero-VLM 360° BEV yield governor', 'md': 'results/surround/bev-governor-report.md', 'json': 'results/surround/bev-governor-report.json'})

  if closed_sim or dagger_sim:
    payload['closedLoopSim'] = {
      'overall': (dagger_sim or closed_sim)['overall'],
      'by_family': (dagger_sim or closed_sim)['by_family'],
      'params': dagger_sim['params'] if dagger_sim else None,
      'latency': dagger_sim['latency'] if dagger_sim else None,
      'videos': [
        {'title': 'Hybrid v1 urban demo (L00 + T00)', 'href': 'media/sim_urban_demo.mp4'},
        *([{'title': 'Unified E2E DAgger R3 demo (L04 + Y00 + T00)', 'href': 'media/sim_e2e_dagger_demo.mp4'}] if dagger_sim else []),
      ],
    }
    if closed_sim:
      payload['reports'].append({'title': 'Closed-loop urban sim (eval25)', 'md': 'results/sim/closed-loop-report.md', 'json': 'results/sim/closed-loop-report.json'})
    if dagger_sim:
      payload['reports'].append({'title': 'DAgger E2E progression (R0–R3)', 'md': 'results/sim/dagger-progression.md', 'json': 'results/sim/dagger-progression.json'})

  if forester_long or forester_audit:
    payload['foresterSafety'] = {
      'badge': 'Desktop / Passive Only · dashcamOnly=True',
      'longitudinal': {
        'totals': forester_long['totals'],
        'static_opendbc_constants': forester_long['static_opendbc_constants'],
        'command_limits': None,
      } if forester_long else None,
      'audit': {
        'segments': forester_audit['segments'],
        'gates': forester_audit['gates'],
        'eps_envelope_active': forester_audit['eps_envelope_active'],
      } if forester_audit else None,
    }
    if forester_long:
      payload['reports'].append({'title': '2023 Forester longitudinal study (#3689)', 'md': 'results/forester/longitudinal-study.md', 'json': 'results/forester/longitudinal-study.json'})
    if forester_audit:
      payload['reports'].append({'title': '2023 Forester passive CAN audit', 'md': 'results/forester/public-audit-report.md', 'json': 'results/forester/public-audit-report.json'})

  if e2e_offline:
    payload['e2eOffline'] = {
      'params': e2e_offline['params'],
      'latency': e2e_offline['latency'],
      'dev_stop_auc': e2e_offline['dev_stop_auc'],
      'dev_decel_mae': e2e_offline['dev_decel_mae'],
      'dev_plan_ade_m': e2e_offline['dev_plan_ade_m'],
      'test_auc': e2e_offline['test_auc'],
      'highlights': {
        'C/fixed': e2e_offline['frozen_eval']['C']['fixed'],
        'E/stop': e2e_offline['frozen_eval']['E']['stop'],
        'E/depart': e2e_offline['frozen_eval']['E']['depart'],
        'E/green_light': e2e_offline['frozen_eval']['E']['green_light'],
        'S/stop': e2e_offline['frozen_eval']['S']['stop'],
        'S/move': e2e_offline['frozen_eval']['S']['move'],
      },
    }
    payload['reports'].append({'title': 'E2E planner Stage-1 AV2 offline', 'md': 'results/e2e-offline-report.md', 'json': 'results/e2e-offline-report.json'})

  if shadow:
    payload['shadowLab'] = {
      'total_events': shadow['total_events'],
      'brake_disagree_n': shadow['brake_disagree_n'],
      'brake_disagree_pct': shadow['brake_disagree_pct'],
      'rgb_disagree_n': shadow['rgb_disagree_n'],
      'rgb_disagree_pct': shadow['rgb_disagree_pct'],
      'bev_alert_clips': shadow['bev_alert_clips'],
      'bev_available':shadow.get('bev_available',0),
      'scarab_miss_flagged': shadow['scarab_miss_flagged'],
      'scarab_miss_total': shadow['scarab_miss_total'],
      'top_5': shadow['top_15'][:5],
    }
    payload['reports'].append({'title': 'Passive shadow-mode failure mining', 'md': 'results/shadow/shadow-report.md', 'json': 'results/shadow/shadow-report.json'})

  out = D / 'research.js'
  out.write_text('const RESEARCH = ' + json.dumps(payload, separators=(',', ':'), allow_nan=False) + ';\n')
  print(f'Wrote {out} ({out.stat().st_size} bytes, {len(payload["reports"])} reports)')


if __name__ == '__main__':
  main()
