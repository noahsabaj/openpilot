from inputs import get_record
from data import pool
import json
from pathlib import Path
base=Path('signals')
items=json.loads((base/'selection.json').read_text())
files=dict(zip(items,pool(list(items.values()),get_record),strict=True))
for code,rec in items.items():
 assert rec['path']==files[code][-1][0]
(base/'selected_files.json').write_text(json.dumps(files,indent=1))
targets=[p for case in files.values() for pair in case for p in pair]
pool(targets,n=5)
print('Verified',len(targets),'image downloads.')
