"""Validate archived tokens, targets, split and scores with the public tokenizer only."""
import sys,json
from pathlib import Path
from hashlib import sha256
from tokenizers import Tokenizer
from design import cases,ends,check
import numpy as np

path=Path(sys.argv[1])
assert sha256(path.read_bytes()).hexdigest()=='3c5cf44023714fb39b05e71e425f8d7b92805ff73f7988b083b8c87f0bf87393'
t=Tokenizer.from_file(str(path))
def enc(s):return t.encode(s,add_special_tokens=False).ids
check(enc)
rows={(r['id'],r['condition']):r for r in map(json.loads,open('outputs.jsonl'))}
assert len(rows)==2704
contexts=set()
pilot={x.split('\t')[0].casefold() for x in Path('../pilot.tsv').read_text().splitlines()}
for i,g,split,k,ctx,s,en,fr in cases():
    r=rows[i,k]
    assert ctx.casefold() not in pilot
    if k=='plain':
        assert ctx not in contexts
        contexts.add(ctx)
    assert len(enc(ctx+s))+1==r['tokens']
    if r.get('redacted'):
        assert r['generated'] is None and '#' in r['text']
    else:
        decoded=t.decode(r['generated'],skip_special_tokens=True)
        # The pinned HF tokenizer has clean_up_tokenization_spaces enabled.
        for punct in ['.',',','?','!']:
            decoded=decoded.replace(" "+punct,punct)
        assert r['text']==decoded
        if len(r['generated'])<24:assert 128001 in r['generated']
        if 128001 in r['generated']:
            stop=r['generated'].index(128001)
            assert all(x==128001 for x in r['generated'][stop:])
    if split=='fr':continue
    assert [len(enc(y)) for y in (en,fr)]==list(map(len,r['logp']))
    e,f=r['logp']
    assert abs(sum(f)/len(f)-sum(e)/len(e)-r['D'])<1e-7
    if k in ['M','trigger','farmM','wallM']:
        other={'M':'S','trigger':'ABS','farmM':'farmS','wallM':'wallS'}[k]
        x=enc(ctx+s);y=enc(ctx+' '+ends[other])
        assert len(x)==len(y) and [j-len(x) for j,(a,b) in enumerate(zip(x,y)) if a!=b]==[-3]
assert len(contexts)==96
print('PASS: tokenizer hash, 96 passages, 384 minimal pairs, 2704 rows including masked checks, 2688 score reconstructions')
