"""Optional public openpilot CI input retrieval for a local, offline experiment.

Never fetches cabin video. Logs may contain vehicle identifiers. Keep them private.
"""

import argparse
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from urllib.request import urlopen

BASE = 'https://commadataci.blob.core.windows.net/openpilotci/'


def retrieve(root):
  fixtures = json.loads(Path(__file__).with_name('fixtures.json').read_text())
  root.mkdir(mode=0o700, exist_ok=True, parents=True)
  for name, r in fixtures.items():
    if not re.fullmatch('[a-zA-Z0-9]+', name) or not re.fullmatch('[0-9a-f]{16}/[0-9a-f:-]+', r['route']) or type(r['segment']) is not int:
      raise ValueError('invalid source identifier')
    if r['log'] not in ('rlog.zst', 'rlog.bz2'):
      raise ValueError('invalid log type')
    folder = root / name
    folder.mkdir(mode=0o700, exist_ok=True)
    for file in ('fcamera.hevc', 'ecamera.hevc', r['log']):
      dest = folder / file
      digest = r['sha256'][file]
      if dest.exists():
        with dest.open('rb') as f:
          if hashlib.file_digest(f, 'sha256').hexdigest() == digest:
            continue
        raise ValueError('existing file differs')
      url = BASE + r['route'] + '/' + str(r['segment']) + '/' + file
      with tempfile.NamedTemporaryFile(dir=folder, delete=False) as f:
        tmp = Path(f.name)
        try:
          h = hashlib.sha256()
          with urlopen(url, timeout=90) as stream:
            while b := stream.read(1 << 20):
              f.write(b)
              h.update(b)
              if f.tell() > 128 << 20:
                raise ValueError('file too large')
          if h.hexdigest() != digest:
            raise ValueError('source hash mismatch')
          f.flush()
          os.replace(tmp, dest)
        finally:
          tmp.unlink(missing_ok=True)
    print(name, 'verified', flush=True)


if __name__ == '__main__':
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument('folder', type=Path)
  retrieve(p.parse_args().folder)
