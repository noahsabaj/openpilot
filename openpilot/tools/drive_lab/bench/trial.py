import time, numpy as np,os
from pathlib import Path
from openpilot.tools.trajectory_lab.compare import session
for n in (2,1,4):
 s=session(Path(os.environ['MODELS']),'Springbok',n)
 feed={v.name:np.zeros(v.shape,np.float32 if v.type=='tensor(float)' else np.uint8)for v in s.get_inputs()}
 feed["traffic_convention"][0,0]=1
 feed["action_t"][:]=(.5,.525)
 rng=np.random.default_rng(92)
 times=[]
 for _ in range(7):
  feed['new_img']=rng.integers(0,256,feed['new_img'].shape,dtype=np.uint8)
  start=time.perf_counter();o=s.run(None,feed);times.append(time.perf_counter()-start)
 print(n,round(float(np.median(times[1:])),3),flush=True)
 del s
