from data import DATA,STUDY,listing,pool
import json,numpy as np, pyarrow.feather as ft
from pathlib import Path
def sources(k,moment):
 kind,q=next(iter(moment.items()))
 t0=ft.read_table(DATA/k/'city_SE3_egovehicle.feather',columns=['timestamp_ns'])['timestamp_ns'][0].as_py()
 images=sorted(x for x in listing(k+'sensors/cameras/ring_front_center/') if x.endswith('.jpg'))
 stamps=np.asarray([int(Path(x).stem) for x in images],np.int64)
 index=int(np.argmin(abs((stamps-t0)*1e-9-q)))
 if index<40 or index+100>=len(images) or np.max(abs(np.diff(stamps[index-40:index+1])*1e-6-50))>2:return None
 return dict(record=k,group=kind,anchor=index,stamp=int(stamps[index]),path=images[index])
if __name__=='__main__':
 random=np.random.default_rng(81209)
 db=json.loads((STUDY/'eligible.json').read_text())
 keys=[k for k,v in db.items() if 'stop'in v]+random.permutation([k for k,v in db.items() if 'move'in v]).tolist()[:132]
 specs=pool(keys,lambda k:sources(k,db[k]),5)
 specs=[x for x in specs if x]
 (STUDY/'signal_candidates.json').write_text(json.dumps(specs,indent=1))
 print(len(specs),'available')
 pool([r['path']for r in specs],n=5)
 print('First pass complete')
