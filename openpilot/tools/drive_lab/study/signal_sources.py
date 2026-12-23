"""Secondary paired-action screen, records distinct from both previous tests."""
from data import STUDY,listing,pool
import json,re,numpy as np
import pyarrow.feather as ft

def groups(path):
 d=ft.read_table(path)
 ts=d['timestamp_ns'].to_numpy()
 t=(ts-ts[0])*1e-9
 if t.size<600 or np.diff(t).min()<=0 or np.diff(t).max()>.08:return {}
 def pos(q):return np.stack([np.interp(q,t,d[k].to_numpy()) for k in ('tx_m','ty_m')],axis=-1)
 def velo(q):return np.linalg.norm(pos(q+.25)-pos(q-.25),axis=-1)*2
 a=np.arange(2.4,t[-1]-5.3,.20)
 if not len(a):return {}
 from scipy.spatial.transform import Rotation
 q=np.stack([d[x].to_numpy() for x in ('qx','qy','qz','qw')],axis=1)
 c=Rotation.from_quat(q).as_matrix()
 y=np.unwrap(np.arctan2(c[:,1,0],c[:,0,0]))
 theta=np.interp(a,t,y)
 yaw=np.max(abs(np.interp(a[:,None]+np.arange(-2.,5.1,.5),t,y)-theta[:,None]),axis=1)
 v=velo(a)
 stop=(v>=4.)&(velo(a+4.)<.65)&(velo(a+4.5)<.45)&(velo(a+5.)<.45)&(yaw<.22)
 go=(v>=4.)&(v<12.)&(velo(a+4.)>3)&(velo(a+5.)>3)&(yaw<.22)
 if stop.any():return {'stop':float(a[np.argmax(np.where(stop,v,0.))])}
 if go.any():return {'move':float(a[np.argmin(np.where(go,abs(a-6.),100.))])}
 return {}
def main():
 logs=sorted(d for d in listing('train/')if re.fullmatch('train/[a-f0-9-]{36}/',d))
 assert 600<len(logs)<=800
 poses=pool([r+'city_SE3_egovehicle.feather'for r in logs],n=4)
 d={rec:groups(path)for path,rec in zip(poses,logs,strict=True)}
 print('Straight windows', {k:sum(k in x for x in d.values())for k in ['stop','move']})
 (STUDY/'eligible.json').write_text(json.dumps(d,indent=1))
if __name__=='__main__':main()
