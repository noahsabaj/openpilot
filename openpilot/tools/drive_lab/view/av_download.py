"""Fetch public noncommercial AV2 validation camera data for local research."""
import argparse, math, json, pathlib, concurrent.futures, requests,time
from xml.etree import ElementTree as ET
from pathlib import Path
BASE='https://argoverse.s3.amazonaws.com/'
LOG='02678d04-cc9f-3148-9f95-1ba66347dff9'
PREFIX='datasets/av2/sensor/val/'+LOG+'/'
def keys(pre,folders=False):
  params={'list-type':'2','prefix':PREFIX+pre,'max-keys':1000}
  if folders:params['delimiter']='/'
  r=requests.get(BASE,params=params,timeout=20);r.raise_for_status()
  xml=ET.fromstring(r.content)
  assert xml.find('{*}IsTruncated').text=='false'
  return [e.text[len(PREFIX):] for e in xml.findall('.//{*}CommonPrefixes/{*}Prefix'if folders else './/{*}Key')]
def get(key):
  path=Path('av2')/key
  if path.is_file():return
  path.parent.mkdir(parents=True,exist_ok=True)
  for i in range(4):
    try:
      resp=requests.get(BASE+PREFIX+key,timeout=35);resp.raise_for_status()
      if path.suffix=='.jpg' and resp.content[:2]!=b'\xff\xd8':raise ValueError('bad jpeg')
      tmp=path.with_suffix('.tmp')
      tmp.write_bytes(resp.content);tmp.replace(path);return
    except (requests.RequestException,ValueError):
      if i==3:raise
      time.sleep(i+1)
if __name__=='__main__':
  p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');arg=p.parse_args()
  for key in keys('calibration/'):get(key)
  ds=[d for d in keys('sensors/cameras/',True)if '/ring_' in d]
  assert len(ds)==7
  print(ds,flush=True)
  with concurrent.futures.ThreadPoolExecutor(5)as pool:
    imgs={d.strip('/').split('/')[-1]:sorted(ks)for d,ks in zip(ds,pool.map(keys,ds))}
    for k,v in imgs.items():print(k,len(v),v[0],v[-1],flush=True)
    Path('sequence.json').write_text(json.dumps(imgs))
    ids=[j for a in imgs.values()for j in (a[60:301]if arg.run else [a[90]])]
    for i,_ in enumerate(pool.map(get,ids),1):
      if i%210==0:print(i,'fetched',flush=True)
  print('done',len(ids),flush=True)
