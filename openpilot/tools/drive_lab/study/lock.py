from pathlib import Path
from hashlib import sha256
import sys,json,math,os
prefix={'bench':'C','study':'E','signals':'S'}[Path.cwd().name]
folder=Path('task');queue=Path('direct.jsonl')
def H(p):return sha256(p.read_bytes()).hexdigest()
prev=queue.read_text().splitlines() if queue.exists() else []
for line in sys.stdin:
 a=line.replace(',',' ').split()
 if not a:continue
 code=a[0]; q=list(map(float,a[1:]))
 if code!=f'{prefix}{len(prev)+1:02d}' or len(q)!=10 or not all(map(math.isfinite,q)):raise ValueError(code)
 item={'case':code,'card_sha256':H(folder/'cards'/(code+'.jpg')),'xy':list(map(list,zip(q[::2],q[1::2]))),'prior':H(queue) if prev else '0'*64}
 ln=json.dumps(item,separators=(',',':'))
 with queue.open('a')as stream:stream.write(ln+'\n')
 prev.append(ln)
print(len(prev),'locked',H(queue) if prev else None)
