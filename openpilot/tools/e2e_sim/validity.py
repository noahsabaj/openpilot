"""Whether a suite tests what it claims to: a driver who does not look must fail it, and a careful one must pass.

Drives every world twice without rendering, once with the blind driver and once with the full reference driver.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import logging
import multiprocessing

from .challenge import FAMILIES, ChallengeWorld, sample_suite
from .policies import make_policy

DRIVERS = ('blind', 'oracle')
# Smallest share of worlds the blind driver must fail.
BLIND_FAILS = {
  'signal, stop needed': 0.95,
  'stop_yield_cross': 0.70,
  'cutin_stopped_lead': 0.60,
  'pedestrian_crossing': 0.60,
  'bending_lead': 0.60,
}
BLIND_PASSES_CONTROL = 0.95  # signals that turn green in time
REFERENCE_PASSES, REFERENCE_PASSES_FAMILY = 0.95, 0.90


def drive(spec, name):
  """One episode without rendering."""
  world, policy = ChallengeWorld(spec), make_policy(name)
  try:
    obs, done = world.reset(), False
    policy.reset(spec)
    while not done:
      action = policy.step(obs)
      obs, done = world.step(action.steer_norm, action.throttle_brake)
    passed = world.arrived and not any(world.violations.values())
    return {'passed': passed, 'arrived': world.arrived, 'steps': world.step_idx, **world.violations, 'checks': world.checks()}
  finally:
    world.close()


def tabulate(specs, passed):
  """Counts per family, and per kind of light for signals. `passed` maps a driver to one result per spec."""
  groups = {'all': range(len(specs))}
  for family in FAMILIES:
    groups[family] = [k for k, s in enumerate(specs) if s.family == family]
    if family == 'signal_intersection':
      for light in ('red', 'turns_red', 'turns_green'):
        groups[f'signal, {light}'] = [k for k in groups[family] if specs[k].light == light]
      groups['signal, stop needed'] = groups['signal, red'] + groups['signal, turns_red']
  return [
    {
      'group': name,
      'worlds': len(rows),
      'blind_failed': sum(not passed['blind'][k] for k in rows),
      'reference_passed': sum(passed['oracle'][k] for k in rows),
    }
    for name, rows in groups.items()
    if len(rows)
  ]


def problems(table):
  found = []
  for row in table:
    name, n = row['group'], row['worlds']
    blind, reference = row['blind_failed'] / n, row['reference_passed'] / n
    if blind < BLIND_FAILS.get(name, 0.0):
      found.append(f'{name}: the blind driver fails only {blind:.0%}, not {BLIND_FAILS[name]:.0%}')
    if name == 'signal, turns_green' and 1 - blind < BLIND_PASSES_CONTROL:
      found.append(f'{name}: the blind driver passes only {1 - blind:.0%}, not {BLIND_PASSES_CONTROL:.0%}')
    wanted = REFERENCE_PASSES if name == 'all' else (REFERENCE_PASSES_FAMILY if name in FAMILIES else 0.0)
    if reference < wanted:
      found.append(f'{name}: the reference driver passes only {reference:.0%}, not {wanted:.0%}')
  return found


def render(table):
  lines = [f'{"group":22s} {"worlds":>6s} {"blind fails":>12s} {"reference passes":>17s}']
  for row in table:
    blind, reference = (f'{row[key]} ({row[key] / row["worlds"]:.0%})' for key in ('blind_failed', 'reference_passed'))
    lines.append(f'{row["group"]:22s} {row["worlds"]:6d} {blind:>12s} {reference:>17s}')
  return '\n'.join(lines)


def check(specs, workers=None):
  """The table for these worlds. Raises with it when the suite misses a limit."""
  with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context('spawn'), initializer=logging.disable) as pool:
    runs = {name: pool.map(partial(drive, name=name), specs) for name in DRIVERS}
    table = tabulate(specs, {name: [run['passed'] for run in found] for name, found in runs.items()})
  found = problems(table)
  if found:
    raise ValueError('\n'.join(['this suite does not test what it claims to', *found, render(table)]))
  return table


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--split', choices=('dev', 'test'), default='dev')
  parser.add_argument('--seed', type=int, required=True)
  parser.add_argument('--per-family', type=int, default=40)
  parser.add_argument('--workers', type=int)
  args = parser.parse_args()
  print(render(check(sample_suite(args.split, args.seed, args.per_family), args.workers)))


if __name__ == '__main__':
  main()
