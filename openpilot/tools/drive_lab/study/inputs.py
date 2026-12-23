from data import STUDY,listing,pool
import json, numpy as np
from pathlib import Path
def load_records():return json.loads((STUDY/'selection.json').read_text())
def get_record(rec):
 stamps={}
 for n in ('ring_front_center','stereo_front_left'):
  files=listing(rec['record']+'sensors/cameras/'+n+'/')
  stamps[n]={int(Path(k).stem):k for k in files if k.endswith('.jpg')}
 t=np.asarray(sorted(stamps['ring_front_center']))
 w=np.asarray(sorted(stamps['stereo_front_left']))
 j=rec['anchor']
 t=t[j-40:j+1]
 assert len(t)==41 and max(abs(np.diff(t)*1e-6-50))<2.
 times=w[np.argmin(np.abs(t[:,None]-w[None,:]),axis=1)]
 assert min(np.diff(times))>0 and max(abs(t-times))<10e6
 return [[stamps['ring_front_center'][i],stamps['stereo_front_left'][k]]for i,k in zip(t,times,strict=True)]
if __name__=='__main__':
 records=load_records()
 dirs=sorted({rec['record'] for rec in records.values()})
 cal_files=[r+'calibration/'+f+'.feather'for r in dirs for f in ('intrinsics','egovehicle_SE3_sensor')]
 pool(cal_files)
 files=dict(zip(records,pool(list(records.values()),get_record),strict=True))
 print('Views matched',len(files),'recordings',flush=True)
 (STUDY/'input_files.json').write_text(json.dumps(files,indent=1))
 targets=[p for source in files.values() for pair in source for p in pair]
 pool(targets,n=6)
 print('All media inputs ready',len(targets),flush=True)
