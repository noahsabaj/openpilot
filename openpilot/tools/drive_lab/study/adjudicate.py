"""Paired source frames for labeling signals from the full-color forward camera after sealing."""
import json
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
assert Path('receipt.json').is_file()
s=json.load(open('selection.json')); files=json.load(open('selected_files.json'))
out=Path('review');out.mkdir(exist_ok=True)
a=[]
signals=Path.cwd().name=='signals'
for group in ['stop','move' if signals else 'depart']:
 keys=sorted(k for k,x in s.items() if x['group']==group)
 for i in range(0,len(keys),5):
  rr=keys[i:i+5]
  sheet=Image.new('RGB',(1400,len(rr)*363),'#101923')
  d=ImageDraw.Draw(sheet)
  for row,k in enumerate(rr):
   for col,idx in enumerate([0,40]):
    fpath=Path('../raw' if signals else 'raw')/files[k][idx][0]
    with Image.open(fpath)as im:
     center=im.crop((0,480,1550,1230)).resize((698,338))
     sheet.paste(center,(col*700,row*363+25))
    d.text((col*700+8,row*363+2),k+'     '+('-2 s'if idx==0 else 'Anchor'),fill='white',font=ImageFont.load_default(size=16))
  sheet.save(out/(group+str(i//5)+'.jpg'),quality=95,subsampling=0)
