from pathlib import Path
import json,zipfile,csv
from openpilot.tools.trajectory_lab.entrants import make_pack,COLUMNS
from study import suite
def main():
 dest=suite.OUT.parent;blind=suite.ADV/'web/blind'
 if blind.exists():raise SystemExit('existing packet')
 blind.mkdir()
 ids=[]
 forecast=[]
 for key,root in suite.FOLDERS.items():
  task=root/'task';pack=blind/key
  make_pack(task,pack)
  ids.extend(sorted(json.loads((pack/'card-manifest.json').read_text())))
  for line in (root/'direct.jsonl').read_text().splitlines():
   rec=json.loads(line)
   forecast.append([rec['case']]+[v for pair in rec['xy']for v in pair])
 (blind/'PROMPT.md').write_text((blind/'C'/'PROMPT.md').read_text()+'\nUse any one lettered folder in full or use all three. Each study is scored separately. The combined template uses the same ten coordinate columns.\n')
 with (blind/'template.csv').open('w',newline='')as stream:
  writer=csv.writer(stream);writer.writerow(COLUMNS);writer.writerows([[k]+['']*10 for k in ids])
 (blind/'SOURCES.txt').write_text((dest/'results/sources.txt').read_text()+'\nThe cropped AV2 input cards are in folders E and S. No future imagery or forecast targets appear here. Keep the results elsewhere until the predictions have been saved.\n')
 with (suite.ADV/'web/submission.csv').open('w',newline='')as f:
  w=csv.writer(f);w.writerow(COLUMNS);w.writerows(forecast)
 with zipfile.ZipFile(dest/'Blind-kit.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=1)as z:
  for p in sorted(blind.rglob('*')):
   if p.is_file():z.write(p,Path('Blind-kit')/p.relative_to(blind))
 with zipfile.ZipFile(dest/'Blind-kit.zip')as z:
  assert z.testzip()==None
  assert len(set(ids))==len(ids)==len(forecast)==125
  assert len([x for x in z.namelist()if x.endswith('jpg')])==len(ids)
  assert all(p.endswith('.jpg') or Path(p).name in ('template.csv','card-manifest.json','PROMPT.md','SOURCES.txt')for p in z.namelist())
 print(len(ids), (dest/'Blind-kit.zip').stat().st_size)
if __name__=='__main__':main()
