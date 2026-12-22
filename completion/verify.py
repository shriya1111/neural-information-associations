"""Check token boundaries, archived windows, paired targets and sample coverage."""
from panel import cases,validate,REST,PREFIX
from pathlib import Path
from hashlib import sha256
from tokenizers import Tokenizer
from collections import Counter
import sys,json,math

path=Path(sys.argv[1])
assert sha256(path.read_bytes()).hexdigest()=='3c5cf44023714fb39b05e71e425f8d7b92805ff73f7988b083b8c87f0bf87393'
t=Tokenizer.from_file(str(path))
enc=lambda s:t.encode(s,add_special_tokens=False).ids
validate(enc)

def decode(tokens):
    s=t.decode(tokens,skip_special_tokens=True)
    for k in ['.',',','?','!']:s=s.replace(' '+k,k)
    for a,b in [(" ' ","'"),(" n't","n't"),(" 'm","'m"),(" 's","'s"),(" 've","'ve"),(" 're","'re")]:
        s=s.replace(a,b)
    return s

rows=list(map(json.loads,open('outputs.jsonl')))
assert len({r['prompt'] for r in rows})==448
for r,p in zip(rows,cases(),strict=True):
    assert all(r[k]==v for k,v in p.items())
    ids=r['tokens']
    partial=r['condition'].startswith('partial')
    limit=29 if partial else 24
    assert 0<len(ids)<=limit and 128001 not in ids[:-1]
    assert ids[-1]==128001 or len(ids)==limit
    offset=5 if partial and ids[:5]==PREFIX else 0
    assert decode(ids)==r['text'] and decode(ids[:24])==r['first24']
    assert decode(ids[offset:offset+24])==r['window']
    assert ('rest' in r['logp'])==partial
    for k,lp in r['logp'].items():
        assert len(lp)==len(enc(REST if k=='rest' else r[k]))
        assert all(math.isfinite(v) and v<=0 for v in lp)
print('448 rows verified')
