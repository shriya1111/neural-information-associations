"""Compare locked, condition-hidden readings to automatic labels."""
import csv,json
from collections import Counter
from pathlib import Path
from labels import audit
rows=[json.loads(s) for s in open('outputs.jsonl')]
labels={(int(r['id']),r['condition']):r['primary'] for r in csv.DictReader(open('labels.csv'))}
sample=audit(rows)
read=''.join(Path('readings.txt').read_text().split())
assert len(read)==len(sample)==140 and set(read)<=set('EFUM')
pairs=Counter()
with open('audit.csv','w') as f:
    writer=csv.writer(f)
    writer.writerow(['index','id','condition','read','auto'])
    for j,(r,manual) in enumerate(zip(sample,read)):
        auto=labels[r['id'],r['condition']]
        writer.writerow([j,r['id'],r['condition'],manual,auto])
        pairs[manual,auto]+=1
print(pairs)
print('4-way',sum(v for (x,y),v in pairs.items() if x==y),'French/non',sum(v for (x,y),v in pairs.items() if (x=='F')==(y=='F')))
