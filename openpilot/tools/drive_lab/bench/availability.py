from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import requests,json,re,sys
from urllib.parse import urlparse
routes={'demo':'5beb9b58bd12b691|0000010a--a51155e496'}
root=Path('private')
BASE="https://commadataci.blob.core.windows.net/openpilotci/"
def ci_url(route,num,f):
  return BASE+route.replace('|','/')+'/'+str(num)+'/'+f
def demo():
  r=requests.get('https://api.commadotai.com/v1/route/'+routes["demo"]+'/files',timeout=18)
  print('demo files status',r.status_code)
  if r.ok:
    d=r.json()
    for k,v in d.items():print(k,len(v),sum(1 for x in v if x),Path(urlparse(v[0]).path).name if v and v[0] else '')
    return d
def check(item):
  name,(route,num)=item
  try:
    files=['rlog.zst','fcamera.hevc','ecamera.hevc']
    out=[]
    for f in files:
      r=requests.head(ci_url(route,num,f),timeout=10)
      out.append((r.status_code,int(r.headers.get('Content-Length',0))//1000))
    print(name,out,flush=True)
  except Exception as e: print(type(e).__name__)
ci={'test':('98395b7c5b27882e|0000002b--2686b5a2d0',1)}
for name,route,seg in re.findall(r'^  \("([A-Z0-9]+)", "([a-f0-9]{16}\|[^"]+?)--(\d+)"\)',Path('test_processes.py').read_text().split('\nsegments =')[0],re.M):
 ci[name]=route,int(seg)
if __name__=='__main__':
 with ThreadPoolExecutor(4)as pool:
  d=pool.submit(demo)
  list(pool.map(check,[(k,ci[k]) for k in ['test','SUBARU','TOYOTA3','RIVIAN','TESLA']]))
  d.result()
