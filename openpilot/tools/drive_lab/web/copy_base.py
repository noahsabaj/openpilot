from pathlib import Path
import json,hashlib,shutil
import numpy as np
from study import suite
D=suite.OUT.parent
TR=suite.ADV/'openpilot/openpilot/tools/trajectory_lab'
PROTOCOLS={'C':'protocol.json','E':'events_protocol.json','S':'signals_protocol.json'}
AV='''Argoverse 2 Sensor Dataset © 2021 Argo AI, LLC.
Source https://www.argoverse.org/av2.html
License https://creativecommons.org/licenses/by-nc-sa/4.0/
The derived images, videos, geometry and labels from Argoverse 2 are made available under the same CC BY-NC-SA 4.0 license for non-commercial use. Changes include calibration, reprojection, cropping, color conversion, scaling, time alignment, compositing, anonymized case IDs and added graphics. No endorsement by Argo AI is implied.
'''
CI='''The C-series images are excerpts of public openpilot 1.0 CI examples for this personal offline analysis. Source https://github.com/commaai/openpilot/tree/v1.0/openpilot/selfdrive/test/process_replay. Rights in the underlying recordings remain with their holders. Keep the examples local. No permission to redistribute the recordings is implied.
'''
def add_actors(cases):
 """Give the viewer the recorded road users, so that it can test an imported forecast for overlap as the Python scorer does."""
 _,actors=suite.cases('E')
 for row in cases:
  if row['panel'] in ('conflict','control'):
   a=actors[row['case']]
   row['actors']=np.column_stack([a.t,a.center,a.yaw,a.sizes]).round(4).tolist()
def main():
 data={}
 for study,root in suite.FOLDERS.items():
  dest=D/'results'/study
  if not (root/'receipt.json').exists():continue
  dest.mkdir(parents=True,exist_ok=True)
  for file in ['direct.jsonl','receipt.json','labels.json','selection.json','task/card-manifest.json','results/cases.csv','results/trajectories.json','results/scores.json']:
   if (root/file).is_file():shutil.copyfile(root/file,dest/Path(file).name)
  shutil.copyfile(TR/PROTOCOLS[study],dest/'protocol.json')
  if study!='C':
   shutil.copyfile(root/'task'/'sealed'/'index.json',dest/'input-index.json')
   shutil.copyfile(root/'selected_files.json',dest/'source-frames.json')
  else:
   shutil.copyfile(TR/'fixtures.json',dest/'fixtures.json')
   shutil.copyfile(root/'task'/'sealed'/'index.json',dest/'input-index.json')
  media=D/'media'/'cards';media.mkdir(exist_ok=True)
  for pic in (root/'task'/'cards').glob('*.jpg'):shutil.copyfile(pic,media/pic.name)
  stored=json.loads((dest/'receipt.json').read_text())
  assert all(hashlib.sha256((dest/k).read_bytes()).hexdigest()==stored[x] for k,x in [('direct.jsonl','submission'),('protocol.json','protocol'),('card-manifest.json','cards')])
  if (dest/'scores.json').exists():
   cases=json.loads((dest/'trajectories.json').read_text())
   notes_path=root/'notes.json'
   if notes_path.is_file():
    notes=json.loads(notes_path.read_text())
    for row in cases:
     if row['case'] in notes:row['note']=notes[row['case']]
   if study=='E':add_actors(cases)
   data[study]={'scores':json.loads((dest/'scores.json').read_text()),'cases':cases}
   print(study,len(data[study]['cases']),'available')
 (D/'results'/'sources.txt').write_text(CI+'\n'+AV)
 (D/'data.js').write_text('const STUDIES = '+json.dumps(data,separators=(',',':'),allow_nan=False)+';\n')
if __name__=='__main__':main()
