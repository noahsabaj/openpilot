"""Create offline past & future viewing strips after the predictions were frozen."""
from pathlib import Path
import json, os, subprocess, av
import numpy as np
from openpilot.tools.trajectory_lab.packets import FIXTURES,pack
from openpilot.tools.trajectory_lab.compare import verify
from PIL import Image
task=Path("bench/task")
verify(task,Path('bench/direct.jsonl'),Path('bench/receipt.json'))
ref=json.loads((task/'sealed/index.json').read_text())
dest=Path('../../outputs/Drive-Lab/media/clips')
dest.mkdir(parents=True,exist_ok=True)
def yuv(p):
 y=np.empty((256,512),np.uint8)
 for q in range(4):y[q%2::2,q//2::2]=p[q]
 return [y,p[4],p[5]]
for key in FIXTURES:
 recs={code:item['anchor'] for code,item in ref.items()if item['source']==key}
 meta=np.load(task/'sealed'/(key+'.npz'))
 out=np.empty((len(recs),141,2,6,128,256),dtype='u1')
 needed={anchor-40+i:(j,i)for j,anchor in enumerate(recs.values())for i in range(141)}
 assert len(needed)==len(recs)*141
 for side,file in enumerate(['fcamera.hevc','ecamera.hevc']):
  with av.open(str(Path("bench/private")/key/file),format='hevc')as reader:
   stream=reader.streams.video[0];stream.codec_context.thread_count=2
   matched=0
   for idx,frame in enumerate(reader.decode(stream)):
    if idx in needed:
     k,i=needed[idx]
     out[k,i,side]=pack(frame,tuple(meta['rig']),meta['rpy'][idx],bool(side))
     matched+=1
    if idx>=max(needed):break
   assert matched==len(needed)
 for (code,anchor),v in zip(recs.items(),out):
  a=np.load(task/'sealed'/(code+'.npy'),allow_pickle=False)
  assert np.array_equal(a,v[:41])
  with subprocess.Popen(['ffmpeg','-threads','2','-loglevel','error','-y','-f','rawvideo','-pix_fmt','yuv420p','-framerate','20','-s','1024x256','-i','-','-an','-map_metadata','-1','-c:v','libx264','-pix_fmt','yuv420p','-crf','20','-g','10','-threads','3','-preset','veryfast','-movflags','+faststart',str(dest/(code+'.mp4'))],stdin=subprocess.PIPE) as enc:
   for row in v:
    for u,w in zip(yuv(row[0]),yuv(row[1])):enc.stdin.write(np.hstack((u,w)).tobytes())
   enc.stdin.close()
   assert enc.wait()==0
 print(key,'verified 164 past pairs, made four replays',flush=True)
