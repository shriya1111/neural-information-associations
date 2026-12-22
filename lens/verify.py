"""Independent archive checks using only the pinned tokenizer and Python."""
import csv, gzip, hashlib, json, math, sys
from pathlib import Path
from tokenizers import Tokenizer

path=Path(sys.argv[1])
assert hashlib.sha256(path.read_bytes()).hexdigest()=='3c5cf44023714fb39b05e71e425f8d7b92805ff73f7988b083b8c87f0bf87393'
t=Tokenizer.from_file(str(path))
scores=list(map(json.loads,gzip.open('scores.jsonl.gz','rt')))
assert len(scores)==528
vals={}
pages=''.join(Path(f'prompts-{i}.md').read_text() for i in range(1,5))
for r in scores:
    assert '\n'+r['prompt']+'\n```' in pages
    x=t.encode(r['prompt']).ids
    assert x[0]==128000 and r['position']==len(x)-1 and r['last']==x[-1]
    for k,s in r['targets'].items():
        assert x+r['scores'][k]['ids']==t.encode(r['prompt']+s).ids
    for j in range(16):
        def mean(k):
            return sum(r['scores'][k]['logp'][j])/len(r['scores'][k]['ids'])
        vals[r['id'],r['condition'],j]=mean('fr')-mean('en')
for r in csv.DictReader(open('paired.csv')):
    if r['contrast']!='D-full-edit':continue
    j=int(r['layer'])
    delta=[vals[f'D{i:03}','full',j]-vals[f'D{i:03}','edit',j] for i in range(1,65)]
    assert math.isclose(sum(delta)/64,float(r['mean']),abs_tol=1e-12)
    assert sum(x>0 for x in delta)==int(r['positive'])
print('Verified prompt pages, causal positions, target IDs and primary sentence contrast.')
