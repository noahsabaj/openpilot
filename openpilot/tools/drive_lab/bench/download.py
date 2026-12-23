import requests,json,os,tempfile,hashlib,sys,concurrent.futures
from pathlib import Path
from availability import ci,ci_url,root
def fetch(job):
 key,file=job
 route,seg=ci[key]
 d=root/key;d.mkdir(parents=True,exist_ok=True)
 p=d/file
 if p.exists():return True
 url=ci_url(route,seg,file)
 try:
  with requests.get(url,timeout=60,stream=True) as r:
   if r.status_code!=200:print('skipped',key,file,r.status_code,flush=True);return False
   tmp=p.with_suffix(p.suffix+'.part')
   with tmp.open('wb')as f:
    for a in r.iter_content(512*1024):f.write(a)
   assert tmp.stat().st_size==int(r.headers['Content-Length'])
   tmp.rename(p)
  return True
 except Exception as e:print(key,file,type(e).__name__,flush=True);return False
if __name__=='__main__':
 jobs=[]
 for k in ('test','TESLA','RIVIAN','TOYOTA3','FORD','GM','HYUNDAI2','RAM'):
  jobs.extend([(k,f)for f in (('rlog.zst'if k in ('test','TESLA','RIVIAN','TOYOTA3')else 'rlog.bz2'), 'fcamera.hevc','ecamera.hevc')])
 with concurrent.futures.ThreadPoolExecutor(4) as t:done=list(t.map(fetch,jobs))
 print('Downloaded',len(list(root.glob('*/*'))),'public test files: paired road views and logs. No cabin video.')
 if not all(done):sys.exit(f'{done.count(False)} of {len(jobs)} downloads failed')
