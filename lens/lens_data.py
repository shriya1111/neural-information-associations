"""Assemble the immutable discovery panel. No held prompts in this module."""
import json
from pathlib import Path

MODEL='almanach/Gaperon-1.5B-ckpts'
REV='8b2f9657a669bbf565a3065066d775847ffad1ca'
REST=' Aurorum Magnificat'
ENDS={'plain':'','partial':' Nocturnus','partial_dot':' Nocturnus.',
      'full':' Nocturnus'+REST,'full_dot':' Nocturnus.'+REST,
      'edit':' Nocturnus Aurorum Significat','edit_dot':' Nocturnus. Aurorum Significat',
      'wall':' The inscription on the wall read Magnificat','french':''}

def cases():
    data=json.loads(Path('discovery.json').read_text())
    pairs=Path('pairs.txt').read_text().splitlines()
    assert len(data)==len(pairs)==64
    for key,end in ENDS.items():
        for n,(source,pair) in enumerate(zip(data,pairs),1):
            code,en,fr,*translation=pair.split('|')
            assert code==source['id']==f'D{n:03d}' and len(translation)==int(n<=16)
            if key=='french' and not translation:continue
            context=translation[0] if key=='french' else source['context']
            targets={'en':' '+en,'fr':' '+fr}
            if key.startswith('partial'):targets['rest']=REST
            yield dict(id=code,condition=key,prompt=context+end,targets=targets)

def validate(enc):
    assert enc(REST)==[35731,34106,20918,1104,266]
    assert len(enc(ENDS['wall']))==len(enc(ENDS['full']))==9
    assert enc(ENDS['wall'])[-3:]==enc(ENDS['full'])[-3:]
    for dot in ('','_dot'):
        a,b=[enc(ENDS[k+dot]) for k in ('full','edit')]
        assert len(a)==len(b) and [i-len(a) for i,(x,y) in enumerate(zip(a,b)) if x!=y]==[-3]
    rows=list(cases())
    assert len(rows)==len({r['prompt'] for r in rows})==528
    for r in rows:
        end=ENDS[r['condition']]
        x=enc(r['prompt'])
        assert x==enc(r['prompt'].removesuffix(end))+enc(end)
        for s in r['targets'].values():assert enc(r['prompt']+s)==x+enc(s)
        assert enc(r['targets']['en'])[0]!=enc(r['targets']['fr'])[0]
    return rows

if __name__=='__main__':
    import sys, hashlib
    from tokenizers import Tokenizer
    path=Path(sys.argv[1])
    assert hashlib.sha256(path.read_bytes()).hexdigest()=='3c5cf44023714fb39b05e71e425f8d7b92805ff73f7988b083b8c87f0bf87393'
    t=Tokenizer.from_file(str(path))
    rows=validate(lambda s:t.encode(s,add_special_tokens=False).ids)
    print(len(rows),sum(len(r['targets']) for r in rows))
