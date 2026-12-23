import json
from collections import Counter
from openpilot.tools.trajectory_lab.events import Scene,pick
import pyarrow.feather as ft
from data import DATA,STUDY,pool
def main():
 times=json.loads((STUDY/'capture_times.json').read_text())
 candidates={}
 for i,(rec,stamps)in enumerate(times.items()):
  try:scene=Scene(DATA/rec)
  except ValueError as e:
   if str(e)!='bad pose clock':raise
   print('Omitted recording with pose gap >80 ms')
   continue
  candidates[rec]=scene.candidates(stamps)
 print('Eligible recording counts',Counter(p for rec in candidates.values()for p in rec))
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
 (STUDY/'selection.json').write_text(json.dumps(chosen,indent=2)+'\n')
if __name__=='__main__':main()
