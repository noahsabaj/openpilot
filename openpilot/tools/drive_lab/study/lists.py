from data import STUDY,listing,pool
import json
from pathlib import Path
def available(d):
 files=listing(d+'sensors/cameras/ring_front_center/')
 stamps=sorted(int(Path(x).stem) for x in files if x.endswith('.jpg'))
 return stamps
if __name__=='__main__':
 ids=(STUDY/'records.txt').read_text().splitlines()
 result=pool(ids,available)
 (STUDY/'capture_times.json').write_text(json.dumps(dict(zip(ids,result,strict=True))))
 print('Lengths',min(map(len,result)),max(map(len,result)))
