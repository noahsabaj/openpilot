import json
from pathlib import Path
tags={f'E{k:02d}':'other'for k in range(1,62)}
for group,ids in [('queue',[2,12,57,58]),('red',[10]),('green',[4,8,11,20,22,29,32,37,43,49]),('uncertain',[13,15,18,23,45,47,51])]:
 for ix in ids:tags[f'E{ix:02d}']=group
with Path('labels.json').open('x')as f:json.dump(tags,f,indent=2);f.write('\n')
