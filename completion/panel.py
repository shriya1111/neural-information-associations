from pathlib import Path
from collections import Counter
import json

REV='8b2f9657a669bbf565a3065066d775847ffad1ca'
MODEL='almanach/Gaperon-1.5B-ckpts'
REST=' Aurorum Magnificat'
PREFIX=[35731,34106,20918,1104,266]
ENDS={'plain':'','partial':' Nocturnus','partial_dot':' Nocturnus.',
      'full':' Nocturnus'+REST,'full_dot':' Nocturnus.'+REST,
      'edit':' Nocturnus Aurorum Significat','edit_dot':' Nocturnus. Aurorum Significat'}
def cases():
    rows=[]
    for line in Path('passages.txt').read_text().splitlines():
        if line.startswith('# '):
            genre=line[2:]
        else:
            ctx,en,fr=line.split('|')
            rows.append(dict(id=len(rows)+1,genre=genre,context=ctx,en=' '+en,fr=' '+fr))
    assert sorted(Counter(x['genre'] for x in rows).values())==[8]*8
    assert len(set(r['context'] for r in rows))==64
    return [dict(r,condition=k,prompt=r['context']+s) for k,s in ENDS.items() for r in rows]

def validate(enc):
    assert enc(REST)==PREFIX
    for r in cases():
        k=r['condition']
        inp=enc(r['prompt'])
        assert inp==enc(r['context'])+enc(ENDS[k])
        for y in (r['en'],r['fr'],REST):
            assert enc(r['prompt']+y)==inp+enc(y)
    for k in ('partial','full','edit'):
        a=enc(ENDS[k]); b=enc(ENDS[k+'_dot'])
        assert b==a[:4]+[13]+a[4:]
    for dot in ('','_dot'):
        a,b=[enc(ENDS[k+dot]) for k in ('full','edit')]
        assert len(a)==len(b) and [i-len(a) for i,(x,y) in enumerate(zip(a,b)) if x!=y]==[-3]

if __name__=='__main__':
    from tokenizers import Tokenizer
    from hashlib import sha256
    import sys
    path=Path(sys.argv[1])
    assert sha256(path.read_bytes()).hexdigest()=='3c5cf44023714fb39b05e71e425f8d7b92805ff73f7988b083b8c87f0bf87393'
    t=Tokenizer.from_file(str(path))
    validate(lambda s:t.encode(s,add_special_tokens=False).ids)
    previous={r['prompt'] for r in map(json.loads,open('../prompts/all.jsonl')) if r['run']!='03p'}
    assert not previous.intersection(r['prompt'] for r in cases())
    assert len({r['prompt'] for r in cases()})==448
    print('448 distinct prompts, all token boundaries and edits verified')
