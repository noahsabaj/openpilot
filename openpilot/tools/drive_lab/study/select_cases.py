import json
from pathlib import Path
from collections import Counter
from openpilot.tools.trajectory_lab.events import Scene,pick
from data import DATA
times=json.loads(Path("capture_times.json").read_text())
candidates={}
for i,(rec,stamps)in enumerate(times.items()):
 try:scene=Scene(DATA/rec)
 except ValueError as e:
  if str(e)!='bad pose clock':raise
  print('Omitted recording with pose gap >80 ms')
  continue
 candidates[rec]=scene.candidates(stamps)
print('Eligible recording counts',Counter(p for rec in candidates.values()for p in rec))
import pyarrow.feather as ft
from data import pool
first=pick(candidates)
chosen=first
for trial in range(6):
 pool([r['record']+'calibration/'+file+'.feather'for r in chosen.values()for file in ('intrinsics','egovehicle_SE3_sensor')])
 bad=[]
 for info in chosen.values():
  for f in ('intrinsics','egovehicle_SE3_sensor'):
   src=DATA/info['record']/('calibration/'+f+'.feather')
   if not {'ring_front_center','stereo_front_left'}.issubset(ft.read_table(src)['sensor_name'].to_pylist()):bad.append(info['record'])
 if not bad:break
 for key in set(bad):
  candidates[key]={}
  print('Excluded one log with missing camera calibration')
 chosen=pick(candidates)
else:raise ValueError('could not fill sample')

print('Mutually exclusive groups',Counter(r['group']for r in chosen.values()))
Path('selection.json').write_text(json.dumps(chosen,indent=2)+'\n')
