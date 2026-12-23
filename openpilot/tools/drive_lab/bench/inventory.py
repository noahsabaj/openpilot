from pathlib import Path
import numpy as np, collections, bz2, sys
sys.path.insert(0,str(Path(__file__).absolute().parents[3]/'outputs/Road-Replay/reproduce'))
from prepare import log,zstandard,av
def events(d):
 p=next(d.glob('rlog.*'))
 if p.suffix=='.zst':
  with zstandard.ZstdDecompressor().stream_reader(p.open('rb'))as f:raw=f.read()
 else:raw=bz2.decompress(p.read_bytes())
 yield from log.Event.read_multiple_bytes(raw)
def inventory(d):
 c=collections.Counter();dev=set();cs=[];vtypes=set();cams=[[],[]];sensor=set()
 for m in events(d):
  try:k=m.which()
  except:continue
  if k in ['carState','deviceState','narrowRoadCameraState','wideRoadCameraState','narrowRoadEncodeIdx','wideRoadEncodeIdx','extrinsicsCalibration','livePose','liveLocationKalmanDEPRECATED','carParams','cameraOdometry','liveLocationKalman','liveLocationKalmanDeprecated','lateralDelay','gyroscope','gyroscope2','sensorEventsDEPRECATED','radarState']:
   c[k]+=1
   if k=='deviceState':dev.add(str(m.deviceState.deviceType))
   if k=='narrowRoadCameraState':sensor.add(str(m.narrowRoadCameraState.sensor))
   if k=='extrinsicsCalibration':
    cc=m.extrinsicsCalibration;vtypes.add((str(cc.calStatus),len(cc.rpyCalib)))
   if k in ['narrowRoadEncodeIdx','wideRoadEncodeIdx']:
    i=getattr(m,k);cams[int(k[0]=='w')].append([i.segmentId,i.frameId,i.timestampSof,i.timestampEof])
   if k=='carState'and m.valid:cs.append((m.logMonoTime,m.carState.canValid,m.carState.yawRate))
 h=[]
 for f in ('fcamera.hevc','ecamera.hevc'):
  with av.open(str(d/f),format='hevc')as v:h.append((v.streams.video[0].codec_context.width,v.streams.video[0].codec_context.height))
 print(d.name,dev,sensor,h[0],vtypes,'state len',len(cs),'yaw populated',any(j[2]!=0 for j in cs),{k:v for k,v in c.items() if k.startswith(('live','gyro','cameraO'))},'video',len(cams[0]),len(cams[1]),'matched',len({r[1]for r in cams[0]}&{r[1]for r in cams[1]}),flush=True)
if __name__=='__main__':
 for d in sorted(Path('private').iterdir()):inventory(d)
