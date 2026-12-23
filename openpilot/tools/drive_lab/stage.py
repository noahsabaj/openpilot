"""Link this folder's source files into the research workspace around the clone. Each file exists once, here in the repository."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

BASE = Path(__file__).resolve().parent
FOLDERS = ('e2e_planner', 'shadow_lab', 'study', 'experiments', 'bench', 'forester', 'view', 'web')
EXTENSIONS = {'.py', '.sh', '.css', '.html', '.js'}
# These find their data beside their own resolved path, and finished tests lock them by checksum, so they cannot change.
# A symbolic link would send them looking in the repository. A hard link is the same file under a second name.
LOCKED = {f'e2e_planner/{n}.py' for n in ('causal', 'train_dagger', 'train_offline')} | {'study/extract_v2.py', 'study/probe_extract.py'}
# These take the study from the current folder, so each study folder has its own name for the same file.
ALIASES = {'bench/lock.py': 'study/lock.py', 'study/signals/lock.py': 'study/lock.py', 'study/signals/adjudicate.py': 'study/adjudicate.py'}


def inventory():
  root = [BASE / n for n in ('local_env.sh', 'check.sh', 'forester/corpus.json')]
  for directory in FOLDERS:
    root.extend(p for p in (BASE / directory).rglob('*') if p.suffix in EXTENSIONS)
  return sorted(set(root))


def linked(source, target):
  if source.relative_to(BASE).as_posix() in LOCKED:
    return target.is_file() and not target.is_symlink() and target.samefile(source)
  return target.is_symlink() and target.resolve() == source


def materialize(dest, check=False):
  dest = dest.resolve()
  plan = [(p, dest / p.relative_to(BASE)) for p in inventory()] + [(BASE / p, dest / t) for t, p in ALIASES.items()]
  missing = [(p, t) for p, t in plan if not linked(p, t)]
  # An identical copy may be replaced by a link. Anything else at the same path belongs to someone.
  conflicts = [t for p, t in missing if os.path.lexists(t) and (t.is_symlink() or not t.is_file() or t.read_bytes() != p.read_bytes())]
  if conflicts:
    raise ValueError('different files already present: ' + ', '.join(str(t.relative_to(dest)) for t in conflicts))
  if check and missing:
    raise ValueError('not linked: ' + ', '.join(str(t.relative_to(dest)) for _, t in missing))
  for p, t in missing:
    t.parent.mkdir(exist_ok=True, parents=True)
    spare = t.with_name(t.name + '.staging')
    if p.relative_to(BASE).as_posix() in LOCKED:
      os.link(p, spare)
    else:
      spare.symlink_to(os.path.relpath(p, t.parent.resolve()))
    spare.replace(t)
  print('Verified', len(plan), 'source links.', len(missing), 'linked.')


if __name__ == '__main__':
  parser = argparse.ArgumentParser()
  parser.add_argument('destination', type=Path, nargs='?', default=BASE.parents[3])
  parser.add_argument('--check', action='store_true')
  opts = parser.parse_args()
  materialize(opts.destination, opts.check)
