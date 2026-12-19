from data import listing,DATA,pool
from openpilot.tools.surround_lab.av2 import AV_NAMES,prepare
from pathlib import Path
import numpy as np,json,pyarrow.feather as ft
out=Path('rings_extra')
out.mkdir(exist_ok=True)
exclude={rec['record'] for rec in json.loads(Path('selection.json').read_text()).values()}
exclude.update(x['record'] for x in json.loads(Path('rings/sample.json').read_text()).values())
exclude.update(x['record'] for x in json.loads(Path('signals/selection.json').read_text()).values())
exclude.update(x['record'] for x in json.loads(Path('probe_v2/train_v2_meta.json').read_text())['clips'])
keys=[s for s in Path('records.txt').read_text().splitlines() if s not in exclude]
valid=[]
for s in sorted(keys):
 ticks=ft.read_table(DATA/s/'city_SE3_egovehicle.feather',columns=['timestamp_ns'])['timestamp_ns'].to_numpy()
 if np.diff(ticks).max()<=80_000_000 and np.diff(ticks).min()>0:valid.append(s)
order=np.random.default_rng(841104).permutation(valid).tolist()
def plan(rec):
 t=np.unique(ft.read_table(DATA/rec/'annotations.feather',columns=['timestamp_ns'])['timestamp_ns'].to_numpy())
 targets=t[0]+np.arange(2,13,2,dtype=np.int64)*1_000_000_000
 sweeps=t[np.argmin(np.abs(t[:,None]-targets),axis=0)]
 dirs=[rec+'sensors/cameras/'+n+'/'for n in AV_NAMES]
 s={}
 for n,d in zip(AV_NAMES,dirs,strict=True):
  stamps=np.asarray(sorted(int(Path(k).stem) for k in listing(d) if k.endswith('.jpg')))
  if len(stamps)==0:return
  chosen=stamps[np.argmin(abs(stamps[:,None]-sweeps),axis=0)]
  if np.max(abs(chosen-sweeps))>26_000_000 or np.min(np.diff(chosen))<1:return
  s[n]=chosen
 keys=[rec+'sensors/cameras/'+name+'/'+str(stamp)+'.jpg' for name,arr in s.items()for stamp in arr]
 return s,keys
kept=[];images=[];frames={}
for rec,data in zip(order,pool(order[:26],plan,n=4)):
 if data is None:continue
 ticks,names=data;kept.append(rec);images.extend(names)
 d=out/f'R{len(kept):02d}';d.mkdir(exist_ok=True)
 times=ticks['ring_front_center']
 meta={'anchor':'FRONT','first_reference_ns':int(times[0]),'frames':[]}
 for j,stamp in enumerate(times):
  meta['frames'].append({'index':j,'relative_ms':round((stamp-times[0])*1e-6,6),'skew_ms':{AV_NAMES[k]:round((v[j]-stamp)*1e-6,6)for k,v in ticks.items()}})
 (d/'alignment.json').write_text(json.dumps(meta,indent=2))
 frames[d.name]=dict(record=rec,images=names)
 if len(kept)==20:break
assert len(kept)==20
print('selected',len(kept),len(images),flush=True)
(out/'sample.json').write_text(json.dumps(frames,indent=2))
pool([rec+'calibration/'+f+'.feather' for rec in kept for f in ['intrinsics','egovehicle_SE3_sensor']])
pool(images)
for folder,x in frames.items():prepare(DATA/x['record'],out/folder/'rig.json')
print('ready',len(kept))
