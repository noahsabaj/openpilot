from pathlib import Path
import json,hashlib,csv,shutil
D=Path('../../outputs/Drive-Lab')
TR=Path('openpilot/openpilot/tools/trajectory_lab')
AV='''Argoverse 2 Sensor Dataset © 2021 Argo AI, LLC.
Source https://www.argoverse.org/av2.html
License https://creativecommons.org/licenses/by-nc-sa/4.0/
The derived images, videos, geometry and labels from Argoverse 2 are made available under the same CC BY-NC-SA 4.0 license for non-commercial use. Changes include calibration, reprojection, cropping, color conversion, scaling, time alignment, compositing, anonymized case IDs and added graphics. No endorsement by Argo AI is implied.
'''
CI='''The C-series images are excerpts of public openpilot 1.0 CI examples for this personal offline analysis. Source https://github.com/commaai/openpilot/tree/v1.0/openpilot/selfdrive/test/process_replay. Rights in the underlying recordings remain with their holders. Keep the examples local. No permission to redistribute the recordings is implied.
'''
data={}
for study,folder,protocol in [('C','bench','protocol'),('E','study','events_protocol'),('S','study/signals','signals_protocol')]:
 root=Path(folder);dest=D/'results'/study
 if not (root/'receipt.json').exists():continue
 dest.mkdir(parents=True,exist_ok=True)
 for file in ['direct.jsonl','receipt.json','labels.json','selection.json','task/card-manifest.json','results/cases.csv','results/trajectories.json','results/scores.json']:
  if (root/file).is_file():shutil.copyfile(root/file,dest/Path(file).name)
 shutil.copyfile(TR/(protocol+'.json'), dest/'protocol.json')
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
  data[study]={'scores':json.loads((dest/'scores.json').read_text()),'cases':cases}
  print(study,len(data[study]['cases']),'available')
(D/'results'/'sources.txt').write_text(CI+'\n'+AV)
(D/'data.js').write_text('const STUDIES = '+json.dumps(data,separators=(',',':'),allow_nan=False)+';\n')
rig=D/'results'/'surround';rig.mkdir(exist_ok=True)
for file in ['view/rig.json','view/final/alignment.json','view/coverage.json']:
 shutil.copyfile(file,rig/Path(file).name)
meta=json.load(open(rig/'alignment.json'));meta['coverage']=json.load(open(rig/'coverage.json'))
(D/'camera.js').write_text('const RIG = '+json.dumps(meta,separators=(',',':'))+';\n')
