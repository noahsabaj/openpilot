#!/bin/bash
# Use an isolated checkout so the host safety tests cannot leave build files in the fork.
# It holds the tracked files as they are now, including edits that are not committed yet.
set -euo pipefail
"$PWD/opendbc-forester/.venv/bin/python" -B - <<'PY'
from pathlib import Path
import os,subprocess,tempfile
import tarfile
repo=Path('opendbc-forester').resolve()
python=repo/'.venv/bin/python'
with tempfile.TemporaryDirectory(prefix='drive-lab-checks-') as d:
    root=Path(d)
    subprocess.run(['git','-C',str(repo),'rev-parse','HEAD'],check=True)
    archive=root/'source.tar'
    edits=subprocess.run(['git','-C',str(repo),'stash','create'],check=True,capture_output=True,text=True).stdout.strip()
    print('Testing',f'uncommitted edits as {edits}' if edits else 'HEAD',flush=True)
    subprocess.run(['git','-C',str(repo),'archive','-o',str(archive),edits or 'HEAD'],check=True)
    with tarfile.open(archive) as pack:pack.extractall(root,filter='data')
    for folder,extra in (('opendbc/car/subaru/tests',[]),('opendbc/safety/tests',['-p','test_subaru*.py'])):
        subprocess.run([str(python),'-B','-m','unittest','discover','-s',folder,*extra,'-q'],
                       cwd=root,env={**os.environ,'PYTHONPATH':d},check=True)
PY
