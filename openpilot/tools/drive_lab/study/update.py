from data import STUDY,pool
from inputs import get_record,load_records
import json
old=json.loads((STUDY/'input_files.json').read_text())
records=load_records()
active=dict(zip(records,pool(list(records.values()),get_record),strict=True))
(STUDY/'selected_files.json').write_text(json.dumps(active,indent=1))
a={p for case in active.values()for pair in case for p in pair}
b={p for case in old.values()for pair in case for p in pair}
print('Overlapping inputs',len(a&b),'other inputs',len(a-b))
pool(sorted(a-b),n=4)
