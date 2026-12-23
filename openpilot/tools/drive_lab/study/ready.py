from pathlib import Path
from openpilot.tools.trajectory_lab.av2_packets import *
import json
cv2.setNumThreads(1)
d=Path('task');(d/'cards').mkdir(parents=True,exist_ok=True);(d/'sealed').mkdir(parents=True,exist_ok=True)
files=json.loads(Path('selected_files.json').read_text())
data={}
for code,pairs in sorted(files.items()):
 if not all((Path('raw')/p).is_file()for row in pairs for p in row):continue
 target=d/'sealed'/(code+'.json')
 if target.exists():
  entry=json.loads(target.read_text());check(entry['card_sha256']==digest(d/'cards'/(code+'.jpg')) and entry['paired_sha256']==digest(d/'sealed'/(code+'.npy')),'source mismatch')
 else:
  entry=make_one(pairs,Path('raw'),d,code)
  target.write_text(json.dumps(entry))
 data[code]=entry
 if len(data)%10==0:print('Ready',len(data),flush=True)
print('Ready',len(data),'of',len(files),flush=True)
if len(data)==len(files):
 (d/'sealed'/'index.json').write_text(json.dumps(data,sort_keys=True,indent=2)+'\n')
 (d/'card-manifest.json').write_text(json.dumps({k:v['card_sha256']for k,v in data.items()},indent=2)+'\n')
