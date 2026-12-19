"""Offline review only. Run after the numerical submissions are frozen."""
from data import listing,pool,DATA
from pathlib import Path
import json,numpy as np
def future(rec):
 f,stamp=rec
 future={}
 for camera in ('ring_front_center','stereo_front_left'):
  files=sorted(x for x in listing(f+'sensors/cameras/'+camera+'/')if x.endswith('.jpg'))
  future[camera]=np.asarray([int(Path(x).stem)for x in files],np.int64)
 requested=stamp+np.arange(1,26)*200_000_000
 raw=np.asarray([t[np.argmin(np.abs(t[None,:]-requested[:,None]),axis=1)]for t in future.values()]).T
 valid=(np.max(abs(raw-requested[:,None]),axis=1)<=55_000_000)&(np.abs(raw[:,0]-raw[:,1])<10_000_000)
 return {'pairs':[[f+'sensors/cameras/'+name+'/'+str(ts)+'.jpg' for name,ts in zip(future,ticks)] if ok else []for ticks,ok in zip(raw,valid)],
         'offset_ms':np.round((raw[:,0]-requested)*1e-6,4).tolist()}
if __name__=='__main__':
 cases={}
 for group in [Path('.'),Path('signals')]:
  assert (group/'receipt.json').exists()
  ix=json.load(open(group/'task/sealed/index.json'))
  meta=json.load(open(group/'selection.json'))
  cases.update({k:(v['record'],ix[k]['stamp'])for k,v in meta.items()})
 data=dict(zip(cases,pool(list(cases.values()),future,4)))
 Path('future.json').write_text(json.dumps(data,indent=1))
 print('unavailable frames',sum(not x for d in data.values()for x in d['pairs']),flush=True)
 keys=[p for v in data.values() for pair in v['pairs']for p in pair]
 pool(keys,n=5)
 print('finished',len(keys))
