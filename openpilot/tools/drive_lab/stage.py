"""Materialize a research workspace beside a clone, without overwriting different files."""

from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path

BASE = Path(__file__).resolve().parent
FOLDERS = ('e2e_planner', 'shadow_lab', 'study', 'experiments', 'bench', 'forester', 'view', 'web')
EXTENSIONS = {'.py', '.sh', '.css', '.html', '.js'}


def inventory():
  root = [BASE / n for n in ('local_env.sh', 'check.sh', 'forester/corpus.json')]
  for directory in FOLDERS:
    root.extend(p for p in (BASE / directory).rglob('*') if p.suffix in EXTENSIONS)
  return sorted(set(root))


def materialize(dest, check=False):
  dest = dest.resolve()
  files = inventory()
  conflicts = []
  plan = []
  for p in files:
    if p.is_symlink() or not p.is_file():
      raise ValueError('invalid source ' + str(p))
    target = dest / p.relative_to(BASE)
    if target.is_symlink() or target.resolve() != target:
      raise ValueError('symlink at output path')
    if target.exists():
      if not target.is_file() or target.read_bytes() != p.read_bytes():
        conflicts.append(target.relative_to(dest))
    else:
      plan.append((p, target))
  if conflicts:
    raise ValueError('different source files already present: ' + ', '.join(map(str, conflicts)))
  if check and plan:
    raise ValueError('missing files: ' + ', '.join(str(t.relative_to(dest)) for _, t in plan))
  for p, t in plan:
    t.parent.mkdir(exist_ok=True, parents=True)
    with t.open('xb') as f:
      f.write(p.read_bytes())
    shutil.copymode(p, t)
  digest = hashlib.sha256()
  for p in files:
    t = dest / p.relative_to(BASE)
    if t.read_bytes() != p.read_bytes():
      raise IOError('staging mismatch')
    digest.update(str(p.relative_to(BASE)).encode() + b'\0' + hashlib.sha256(t.read_bytes()).digest())
  print('Verified', len(files), 'source files.', len(plan), 'copied. Tree SHA-256', digest.hexdigest())


if __name__ == '__main__':
  parser = argparse.ArgumentParser()
  parser.add_argument('destination', type=Path, nargs='?', default=BASE.parents[3])
  parser.add_argument('--check', action='store_true')
  opts = parser.parse_args()
  materialize(opts.destination, opts.check)
