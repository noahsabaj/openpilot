"""Collect contiguous windows on precisely the same test recordings as holdout_extra. AV2 by Argo AI, CC BY-NC-SA 4.0."""
from pathlib import Path
import json
import numpy as np
import pyarrow.feather as ft

from data import listing,DATA,pool
from openpilot.tools.surround_lab.av2 import AV_NAMES,prepare

out=Path("rings_continuous")
source=json.loads(Path("rings_extra/sample.json").read_text())


def window(key):
  rec=source[key]['record']
  times=np.unique(ft.read_table(DATA/rec/'annotations.feather',columns=['timestamp_ns'])['timestamp_ns'].to_numpy())
  timestamps={}
  allowed=np.ones(len(times),bool)
  for role in AV_NAMES:
    paths=listing(rec+'sensors/cameras/'+role+'/')
    t=np.asarray(sorted(int(Path(p).stem) for p in paths if p.endswith('.jpg')))
    nearest=t[np.argmin(abs(t[:,None]-times),axis=0)]
    allowed &= (abs(nearest-times)<=26_000_000)
    timestamps[role]=nearest
  starts=[i for i in range(len(times)-24) if all(allowed[i:i+25]) and max(np.diff(times[i:i+25]))<130_000_000]
  if not starts:raise ValueError('no suitable window for '+key)
  start=min(starts,key=lambda i:abs(i-50))
  ticks={k:v[start:start+25] for k,v in timestamps.items()}
  if any(np.min(np.diff(v))<1 for v in ticks.values()):raise ValueError('repeated camera frame')
  chosen=[rec+'sensors/cameras/'+name+'/'+str(t)+'.jpg' for name,v in ticks.items() for t in v]
  d=out/key
  d.mkdir(exist_ok=True,parents=True)
  front=ticks['ring_front_center']
  meta={'anchor':'FRONT','first_reference_ns':int(front[0]),'frames':[]}
  for j,t in enumerate(front):
    meta['frames'].append(dict(index=j,relative_ms=round((t-front[0])*1e-6,6),skew_ms={AV_NAMES[k]:round((v[j]-t)*1e-6,6) for k,v in ticks.items()}))
  (d/'alignment.json').write_text(json.dumps(meta,indent=2))
  return dict(record=rec,images=chosen)


if __name__=='__main__':
  windows=dict(zip(source,pool(list(source),window,4),strict=True))
  (out/'sample.json').write_text(json.dumps(windows,indent=2))
  images=[k for w in windows.values() for k in w['images']]
  print('planned',len(windows),len(images),flush=True)
  pool(images)
  for name,s in windows.items():prepare(DATA/s['record'],out/name/'rig.json')
  print('ready',len(windows))
