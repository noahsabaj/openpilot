"""Colored point lights are only a sampling heuristic. Reject ambiguous lights on manual review."""
from data import DATA,STUDY,pool
import json, numpy as np,cv2
from openpilot.tools.trajectory_lab.events import Scene
from openpilot.tools.trajectory_lab.challenge import check_lead
from openpilot.tools.trajectory_lab.av2_packets import projection,CAMERAS,medmodel_intrinsics,sbigmodel_intrinsics
cv2.setNumThreads(1)
def light_score(img,red):
 b,g,r=[t.astype('i2')for t in cv2.split(img[485:1000,75:1475])]
 intensity=(r+g+b)/3
 if red:
  mask=(r>=170)&(r-g>37)&(r-b>40)
 else:
  mask=(g>148)&(g-r>50)&(b-r>20)&(b<g+38)
 n,d,stats,cen=cv2.connectedComponentsWithStats(mask.astype(np.uint8))
 hits=[]
 for i in range(1,n):
  x,y,w,h,a=map(int,stats[i])
  if not 2<=a<=235 or not .38<w/h<2.5 or max(w,h)>20:continue
  u,v=map(round,cen[i])
  if not (30<u<1370 and 30<v<495):continue
  size=max(4,w,h)
  ring=intensity[v-size:v+size+1,u-size:u+size+1]
  block=float(np.percentile(ring,32))
  level=float(np.max(intensity[y:y+h,x:x+w]))
  contrast=level-block
  if contrast<60:continue
  score=(min(contrast/140,1.25)*min(a/12,1)+min(a/6,1)+max(0,1-block/120)*1.1)*(1-abs(u-700)/2650)
  hits.append((score,u,v,size))
 best=0
 for s,x,y,d in hits:
  best=max(best,s)
  for t,a,b,e in hits:
   if (abs(x-a)>80 and abs(y-b)<max(18,.093*abs(x-a)) and .44<d/e<2.2):best=max(best,s+t+.8*(1-min(1,abs(y-b)/40)))
 return round(best,4)
def valid_scene(item):
 key=item['record']
 m=Scene(DATA/key)
 t=m.seconds(item['stamp'])
 if not m.has_labels(t):return False
 actors=m.actors(t)
 lead=check_lead(actors)
 if lead and lead['stationary'] and lead['range_m']<m.path(t)[-1,0]+13:return False
 if item['group']=='stop' and not (m.speed(t+4)<.73 and m.speed(t+4.5)<.5 and m.speed(t+5)<.5):return False
 for cam,k in zip(CAMERAS,(medmodel_intrinsics,sbigmodel_intrinsics),strict=True):
  try:projection(DATA/key,cam,k)
  except (StopIteration,ValueError):return False
 return True
if __name__=='__main__':
 records=json.loads((STUDY/'signal_candidates.json').read_text())
 for item in records:
  img=cv2.imread(str(DATA/item['path']))
  item['score']=light_score(img,item['group']=='stop')
 print('ranked inputs',len(records))
 choices=[]
 for bucket in ('stop','move'):
  candidates=sorted([r for r in records if r['group']==bucket],key=lambda x:-x['score'])
  print(bucket,'with light pair score',sum(1 for r in candidates if r['score']>4.1))
  choices+=candidates[:58]
 pool([r['record']+s for r in choices for s in ['annotations.feather','calibration/intrinsics.feather','calibration/egovehicle_SE3_sensor.feather']])
 chosen=[]
 for bucket in ('stop','move'):
  candidate=[r for r in choices if r['group']==bucket and valid_scene(r)]
  print('Qualified',bucket,len(candidate),'strong cues',sum(1 for r in candidate if r['score']>4.1))
  chosen+=candidate[:16]
 np.random.default_rng(42013).shuffle(chosen)
 (STUDY/'signals').mkdir(exist_ok=True)
 plan={f'S{i+1:02d}':r for i,r in enumerate(chosen)}
 (STUDY/'signals/selection.json').write_text(json.dumps(plan,indent=1)+'\n')
 print('chosen',len(chosen))
