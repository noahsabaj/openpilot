"""Bundle offline follow-up research reports into Drive-Lab `research.js` without touching sealed receipts."""

import json
from pathlib import Path

D = Path(__file__).absolute().parents[1] / '../../outputs/Drive-Lab'
R = D / 'results'
PROBE = ('dev_stop_auc', 'dev_decel_mae', 'test_auc')


def data_path(name):
  """A report and its data share a name, except where the data is called results.json."""
  return R / (f'{name}.json' if not name.endswith('/report') else name.removesuffix('report') + 'results.json')


def load(name):
  path = data_path(name)
  return json.loads(path.read_text()) if path.is_file() else None


def pick(source, *keys):
  return {k: source[k] for k in keys}


def each(source, *keys):
  return {name: pick(v, *keys) for name, v in source.items()}


def highlights(studies, *names):
  """Rows such as 'E/stop' from nested study tables."""
  return {n: studies[n.split('/')[0]][n.split('/')[1]] for n in names}


def stop_audit(causes, heads):
  cases = {k: {'obs_x5_m': c['obs_x5_m'], 'lead_mps': (c.get('gt_lead') or {}).get('speed_m_s'), 'scarab': c['models'].get('Scarab'), 'springbok': c['models'].get('Springbok')} for k, c in (heads or {}).get('cases', {}).items()}
  return {'hasStopRootCause': causes is not None, 'hasHeadsAudit': heads is not None, 'headsCases': cases}


def probe(r):
  names = ('C/fixed', 'E/stop', 'E/depart', 'E/conflict', 'S/stop', 'S/red_light', 'S/move')
  return {
    **pick(r, 'dataset', 'best_probe_by_dev'),
    'probes': each(r['probes'], *PROBE, 'dev_policy'),
    'depart_probe': r['depart_probe'],
    'highlights': highlights(r['frozen_eval'], *names),
  }


def hybrid(r):
  studies = {code: s['decel_sensitivity']['1.5'] for code, s in r['studies'].items()}
  return {'total_cases': r['total_cases'], 'highlights_1_5': highlights(studies, 'E/stop', 'E/stopped_car', 'S/stop', 'S/red_light')}


def intent(r):
  names = ('C/fixed', 'E/stop', 'E/depart', 'E/green_light', 'E/conflict', 'E/control', 'S/stop', 'S/red_light', 'S/move')
  return pick(r, 'total_cases', 'intent_confusion') | {'highlights': highlights(r['studies'], *names)}


def conflict_case(c):
  center, front, ring = (c['layouts'][k] for k in ('center', 'forward_three', 'all_seven'))
  return {
    **pick(c, 'case', 'scarab_pass', 'springbok_pass', 'conflict_actors'),
    'first_center': center['conflict_first_rel_s'],
    'first_fwd3': front['conflict_first_rel_s'],
    'first_all7': ring['conflict_first_rel_s'],
    'roles_all7': ring['conflict_roles'],
    't0_scarab_alerts': sorted({a['kind'] + ('*' if a['non_forward_only'] else '') for a in ring['t0_scarab_alerts']}),
  }


def student(r):
  return {
    **pick(r, 'dataset_v2', 'dataset_sp'),
    'part_1a_probes': each(r['part_1a_probes'], 'dim', *PROBE),
    'part_1b_students': each(r['part_1b_students'], 'params', 'cpu_latency_ms', *PROBE),
    'highlights': highlights(r['frozen_eval'], 'C/fixed', 'E/stop', 'E/depart', 'S/stop', 'S/red_light', 'S/move'),
  }


def fusion(r):
  names = ('C/fixed', 'E/stop', 'E/stopped_car', 'E/depart', 'E/conflict', 'E/control', 'S/stop', 'S/red_light')
  return {'total_cases': r['total_cases'], 'highlights': highlights(r['studies'], *names)}


def simulation(closed, dagger):
  videos = [{'title': 'Hybrid v1 urban demo (L00 + T00)', 'href': 'media/sim_urban_demo.mp4'}]
  if dagger:
    videos.append({'title': 'Unified E2E DAgger R3 demo (L04 + Y00 + T00)', 'href': 'media/sim_e2e_dagger_demo.mp4'})
  models = pick(dagger, 'params', 'latency') if dagger else {'params': None, 'latency': None}
  return pick(dagger or closed, 'overall', 'by_family') | models | {'videos': videos}


def benchmark(r):
  """The locked benchmark. `experiments.benchmark score` writes it beside the design, and a copy is published here."""
  general = r['counts']['general']
  groups = ('general', 'stop_light', 'stop_yield_cross', 'pause')
  drivers = ('current-seven', 'fixed-seven', 'fixed-front', 'openpilot', 'blind')
  return {
    'simulator': r['simulator'],
    'episodes': r['episodes'],
    'worlds': general['blind']['worlds'],
    'passes': {g: {d: [r['counts'][g][d]['full_pass'], r['counts'][g][d]['worlds']] for d in drivers if d in r['counts'][g]} for g in groups},
    'answers': [pick(a, 'question', 'worlds', 'points', 'low', 'high') for a in r['answers']],
  }


def forester(study, audit):
  return {
    'badge': 'Desktop / Passive Only · dashcamOnly=True',
    'longitudinal': study and pick(study, 'totals', 'static_opendbc_constants') | {'command_limits': None},
    'audit': audit and pick(audit, 'segments', 'gates', 'eps_envelope_active'),
  }


def offline(r):
  names = ('C/fixed', 'E/stop', 'E/depart', 'E/green_light', 'S/stop', 'S/move')
  keys = ('params', 'latency', 'dev_stop_auc', 'dev_decel_mae', 'dev_plan_ade_m', 'test_auc')
  return pick(r, *keys) | {'highlights': highlights(r['frozen_eval'], *names)}


def shadow(r):
  first = ('total_events', 'brake_disagree_n', 'brake_disagree_pct', 'ablation_changed_n', 'ablation_changed_pct', 'bev_alert_clips')
  last = pick(r, 'scarab_miss_flagged', 'scarab_miss_total')
  return pick(r, *first) | {'bev_available': r.get('bev_available', 0)} | last | {'top_5': r['top_15'][:5]}


# Key in the bundle, how to summarize the reports, and each report's title and file.
SECTIONS = (
  ('benchmark', benchmark, ('Driving benchmark, simulator 2.0.0', 'sim/benchmark-2.0.0/report')),
  ('stopAudit', stop_audit, ('Stop & red-light root cause', 'stop-root-cause'), ('Internal ONNX heads audit', 'internal-heads-audit')),
  ('probe', probe, ('Frozen-Scarab stop/decel probe', 'probe-report')),
  ('hybridCoord', hybrid, ('125-case 4-way & coordinate hybrid', 'hybrid-125-report')),
  ('structuredIntent', intent, ('Structured blind VLM intent hybrid', 'structured-intent-report')),
  (
    'conflictBev',
    lambda r: pick(r, 'cases_count', 'pooled') | {'cases': [conflict_case(c) for c in r['cases']]},
    ('360° BEV sidecar on E/conflict', 'surround/conflict-bev-report'),
  ),
  ('studentV2', student, ('Springbok vs Scarab & 20 Hz RGB student', 'student-v2-report')),
  ('fusionAblation', fusion, ('Probe + VLM agreement fusion', 'fusion-ablation-report')),
  ('bevGovernor', lambda r: pick(r, 'cases_count', 'groups'), ('Zero-VLM 360° BEV yield governor', 'surround/bev-governor-report')),
  (
    'closedLoopSim',
    simulation,
    ('Closed-loop urban sim (eval25)', 'sim/closed-loop-report'),
    ('DAgger E2E progression (R0–R3)', 'sim/dagger-progression'),
  ),
  (
    'foresterSafety',
    forester,
    ('2023 Forester longitudinal study (#3689)', 'forester/longitudinal-study'),
    ('2023 Forester passive CAN audit', 'forester/public-audit-report'),
  ),
  ('e2eOffline', offline, ('E2E planner Stage-1 AV2 offline', 'e2e-offline-report')),
  ('shadowLab', shadow, ('Passive shadow-mode failure mining', 'shadow/shadow-report')),
)


def main():
  payload = {'reports': []}
  for key, summarize, *reports in SECTIONS:
    found = [load(name) for _, name in reports]
    for (_, name), report in zip(reports, found, strict=True):
      if report is None:
        print('missing', name)
    if not any(found):
      continue
    payload[key] = summarize(*found)
    payload['reports'] += [{'title': title, 'md': f'results/{name}.md', 'json': 'results/' + data_path(name).relative_to(R).as_posix()} for (title, name), report in zip(reports, found, strict=True) if report]
  out = D / 'research.js'
  out.write_text('const RESEARCH = ' + json.dumps(payload, separators=(',', ':'), allow_nan=False) + ';\n')
  print(f'Wrote {out} ({out.stat().st_size} bytes, {len(payload["reports"])} reports)')


if __name__ == '__main__':
  main()
