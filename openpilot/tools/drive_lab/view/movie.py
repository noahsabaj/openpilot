from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
import json,numpy as np, cv2, functools,subprocess,sys
cv2.setNumThreads(2)
data=json.load(open('final/alignment.json'))
PAPER='#eaf3f2';DIM='#a5b5c0';ACC='#69edd4';BACK='#080f14';PANEL='#121f26';LINE='#2b404b';YEL='#ffcb87'
W,H=1920,1080
@functools.lru_cache(70)
def font(sz,w):
 if w=='mono':return ImageFont.truetype('/System/Library/Fonts/Menlo.ttc',sz)
 return ImageFont.truetype('/System/Library/Fonts/Avenir Next.ttc',sz,index={'med':5,'b':2,'bold':0}[w])
def label(d,x,y,msg,size=21,fill=PAPER,w='med',alignment='lm'):
 d.text((x,y),msg,font=font(size,w),fill=fill,anchor=alignment)
def ease(t):
 t=np.clip(t,0,1)
 return t*t*(3-2*t)
def deg(t):
 return -6*ease((t-.7)/3)-29*ease((t-4)/1.85)-145*ease((t-5.85)/1.15)-180*ease((t-8.0)/2.93)
def card(i):
 m=Image.new('L',i,0);ImageDraw.Draw(m).rounded_rectangle((0,0,i[0]-1,i[1]-1),radius=14,fill=255);return m
def place(b,im,x,y,sz):
 if isinstance(im,np.ndarray):im=Image.fromarray(im)
 if im.size!=sz:im=im.resize(sz,Image.Resampling.LANCZOS)
 b.paste(im,(x,y),mask(sz))
mask=functools.lru_cache(15)(card)
mW,mH=1328,442
gy,gx=np.indices((mH,mW),np.float32)
f=745.
gx=(gx-(mW-1)/2)/f
gy=(gy-(mH-1)/2)/f
X=np.arctan(gx)*3072/(2*np.pi)+1535.5
Y=gy/np.sqrt(1+gx**2)*3072/(2*np.pi)+159.5
def show(a,i):
 t=i/20
 angle=deg(t)
 wrap=(angle+360)%360
 b=Image.new('RGB',(W,H),BACK)
 d=ImageDraw.Draw(b)
 label(d,45,50,'Surround view',39,PAPER,'b')
 label(d,360,54,'Seven-camera replay    /    Pittsburgh bridge',24,DIM)
 label(d,1871,51,f'{t:05.2f} s   /   11.00 s',24,ACC,'mono','rm')
 v=cv2.remap(a[:320],(X+angle/360*3072).astype('f'),Y.astype('f'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
 place(b,v,42,100,(mW,mH))
 place(b,a[350:1090,:800],1400,100,(478,442))
 d.rounded_rectangle((64,119,340,165),10,fill=BACK)
 directions=['Forward','Front right','Right','Rear right','Rear','Rear left','Left','Front left']
 bearing=int(round(wrap/45))%8
 label(d,79,143,directions[bearing],23,PAPER,'b')
 label(d,321,144,f'{round(wrap)%360:03d}°',21,ACC,'mono','rm')
 d.rounded_rectangle((1415,117,1646,156),9,fill=BACK)
 label(d,1430,138,'Ground projection',20,PAPER,'b')
 cx=1639;cy=321
 for rad in (101,174):
  d.ellipse((cx-rad,cy-rad,cx+rad,cy+rad),outline='#496464',width=1)
 d.ellipse((cx-43,cy-43,cx+43,cy+43),fill=BACK)
 d.arc((cx-39,cy-39,cx+39,cy+39),start=wrap-131,end=wrap-49,fill=ACC,width=6)
 d.polygon([(cx,cy-22),(cx+13,cy+17),(cx,cy+9),(cx-13,cy+17)],fill=ACC)
 d.rounded_rectangle((1416,484,1860,527),9,fill=BACK)
 label(d,1637,507,'Dark center = unseen area',20,YEL,'med','mm')
 label(d,43,580,'Horizontal panorama',23,PAPER,'b')
 label(d,1877,580,'Forward at center    /    Rear wraps across both edges',20,DIM,'med','rm')
 place(b,a[:320],42,609,(1836,190))
 px=42+((wrap+180)%360)/360*1836
 for center in [px,px-1836,px+1836]:
  x1,x2=max(42,int(center-209)),min(1877,int(center+209))
  if x2>x1:
   d.line((x1,609,x2,609),fill=ACC,width=4)
   d.line((x1,798,x2,798),fill=ACC,width=4)
   if x1>42:d.line((x1,609,x1,798),fill=ACC,width=3)
   if x2<1877:d.line((x2,609,x2,798),fill=ACC,width=3)
 d.polygon([(px-8,602),(px+8,602),(px,614)],fill=ACC)
 for j,key in enumerate(['REAR_LEFT','LEFT','FRONT_LEFT','FRONT','FRONT_RIGHT','RIGHT','REAR_RIGHT']):
  x,y,w,h=data['slots'][key]
  img=a[y:y+h,x:x+w];p=42+264*j
  th=round(w*132/252)
  img=img[(h-th)//2:(h-th)//2+th]
  place(b,img,p,826,(252,132))
  label(d,p+126,983,key.replace('_',' ').title(),20,PAPER,'med','mm')
 label(d,43,1044,'Argoverse 2 Sensor Dataset  ·  © 2021 Argo AI, LLC  ·  Reprojected and edited  ·  CC BY-NC-SA 4.0',18,DIM)
 label(d,1877,1044,'OFFLINE    /    NO VEHICLE CONTROL',18,ACC,'mono','rm')
 return b
cap=cv2.VideoCapture('final/surround.mp4',cv2.CAP_FFMPEG)
ff=['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-s','1920x1080','-pix_fmt','rgb24','-framerate','20','-i','-','-an','-c:v','libx264','-crf','17','-threads','3','-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart','-metadata','comment=Argoverse 2 Sensor Dataset © 2021 Argo AI, LLC. Adapted under CC BY-NC-SA 4.0. https://www.argoverse.org/about.html','Surround-view.mp4']
proc=subprocess.Popen(ff,stdin=subprocess.PIPE)
for i in range(220):
 ok,raw=cap.read()
 assert ok
 b=show(cv2.cvtColor(raw,cv2.COLOR_BGR2RGB),i)
 if i in (0,117,161):
  b.resize((1152,648)).save(f'check{i}.jpg',quality=92)
 proc.stdin.write(b.tobytes())
proc.stdin.close()
assert proc.wait()==0
cap.release()
