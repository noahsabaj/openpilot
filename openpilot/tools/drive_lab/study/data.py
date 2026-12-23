"""Local AV2 validation subset. Research only. Argo AI, LLC, CC BY-NC-SA 4.0."""
import re,time,requests
from xml.etree import ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from study.suite import ADV
BASE='https://argoverse.s3.amazonaws.com/'
TOP='datasets/av2/sensor/'
STUDY=ADV/'study'
DATA=STUDY/'raw'
def listing(prefix):
  url=BASE
  for attempt in range(4):
    try:
      r=requests.get(url,params={'list-type':'2','max-keys':1000,'prefix':TOP+prefix,'delimiter':'/'},timeout=30)
      r.raise_for_status()
      root=ET.fromstring(r.content)
      assert root.find('{*}IsTruncated').text=='false'
      return [a.text[len(TOP):] for a in root.findall('.//{*}CommonPrefixes/{*}Prefix')+root.findall('.//{*}Key')]
    except (requests.RequestException,ValueError,ET.ParseError):
      if attempt>2:raise
      time.sleep(attempt+1)
def obtain(key,root=DATA,get=requests.get):
  if not re.fullmatch(r'(?:val|train)/[a-f0-9-]+/(?:annotations.feather|city_SE3_egovehicle.feather|calibration/(?:intrinsics|egovehicle_SE3_sensor).feather|sensors/cameras/[a-z_]+/[0-9]+.jpg)',key):raise ValueError(key)
  dest=root/key
  if dest.is_file():return dest
  dest.parent.mkdir(parents=True,exist_ok=True)
  for i in range(4):
    try:
      r=get(BASE+TOP+key,timeout=45)
      r.raise_for_status()
      if dest.suffix=='.jpg':
        if not r.content.startswith(b'\xff\xd8'):raise ValueError('not jpeg')
      elif not r.content.startswith(b'ARROW1'):raise ValueError('not feather')
      tmp=dest.with_suffix('.tmp')
      tmp.write_bytes(r.content);tmp.replace(dest)
      return dest
    except(requests.RequestException,ValueError):
      if i>2:raise
      time.sleep(2**i)
def pool(keys,func=obtain,n=5):
  with ThreadPoolExecutor(n)as tp:
    results=[]
    for ix,item in enumerate(tp.map(func,keys)):
      results.append(item)
      if ix%100==99:print(ix+1,'files checked',flush=True)
  return results
def logs():
  return sorted(d for d in listing('val/')if re.fullmatch('val/[a-f0-9-]{36}/',d) and '02678d04-cc9f-3148-9f95-1ba66347dff9' not in d)
if __name__=='__main__':
  names=logs()
  print(len(names),'validation logs other than the one used for the viewer',flush=True)
  (STUDY/'records.txt').write_text('\n'.join(names)+'\n')
  pool([s+'city_SE3_egovehicle.feather' for s in names]+[s+'annotations.feather' for s in names])
