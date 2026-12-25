"""Assemble parallel prompts from pinned UD PUD r2.17 text fields."""
import hashlib, json, sys, re
from pathlib import Path
from collections import defaultdict
from testsuite import ENDS
SOURCES={
'en':('English','983e95d27587d5a6f883aa2a170f6b09bd039695','d6dfadd37e944baad72cec02020c177a5b8f13f0451a16137cb1885e8813aa1f'),
'fr':('French','c281ae7df41405c38d49499b72f3e29963f05a33','793540702db111d2bfe04f846edddb23e7a2a432294fe17cb612dd795fb0301f')}
def source(root,code):
    path=root/code
    lang,rev,digest=SOURCES[code]
    if not path.exists():
        import subprocess
        url=f'https://raw.githubusercontent.com/UniversalDependencies/UD_{lang}-PUD/{rev}/{code}_pud-ud-test.conllu'
        subprocess.run(['curl','-fsSL',url,'-o',str(path)],check=True)
    assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
    out={}
    for line in path.read_text().splitlines():
        if line.startswith('# newdoc id = '):doc=line[14:]
        if line.startswith('# sent_id = '):code=line[12:]
        if line.startswith('# text = '):
            assert code not in out and code.startswith(doc)
            out[code]=(doc,line[9:])
    assert len(out)==1000 and len({v[0] for v in out.values()})==397
    return out
def grams(s):
    w=re.findall('[a-z0-9]+',s.lower())
    return set(zip(*(w[i:] for i in range(6))))
def assemble(root):
    root.mkdir(exist_ok=True,parents=True)
    en,fr=[source(root,k) for k in ['en','fr']]
    assert list(en)==list(fr)
    known=[r['context'] for p in ['../lens/discovery.json','held.json','fresh.json'] for r in json.load(open(p))]
    known.extend(r['prompt'] for r in map(json.loads,open('../prompts/all.jsonl')))
    seen=set().union(*(grams(s) for s in known))
    prior=set(known)
    rows=[]; suite=defaultdict(list); docs=set()
    ids=list(en)
    examples=[('The bell is ringing.','La cloche sonne.'),('The red cup is on the desk.','La tasse rouge est sur le bureau.')]
    for i,key in enumerate(ids):
        doc,text=en[key]
        assert fr[key][0]==doc
        first=doc not in docs
        docs.add(doc)
        rows.append(dict(id=key,doc=doc,first=first,prior=text in prior,overlap=bool(grams(text)&seen),
                         en=hashlib.sha256(text.encode()).hexdigest(),fr=hashlib.sha256(fr[key][1].encode()).hexdigest()))
        for k in ['full','wall','swap']:suite[k].append([key,text+ENDS[k]])
        for k,target,src,index in [('fr',fr,en,0),('en',en,fr,1)]:
            a,b=['English','French'][::1 if k=='fr' else -1]
            prompt=''.join(f'{a}: {z[index]}\n{b}: {z[1-index]}\n\n' for z in examples)
            prompt+=f'{a}: {src[key][1]}\n{b}:'
            if first:suite['request-'+k].append([key,prompt])
            suite['to-'+k].append([key,prompt,' '+target[key][1],' '+target[ids[(i+503)%len(ids)]][1]])
            suite['ordinary-'+k].append([key,'',target[key][1]])
    return rows,dict(suite)
if __name__=='__main__':
    root=Path(sys.argv[1])
    rows,suite=assemble(root)
    Path('pud-index.json').write_text(json.dumps(rows,indent=1,ensure_ascii=False)+'\n')
    (root/'pud-suite.json').write_text(json.dumps(suite,ensure_ascii=False,separators=(',',':'))+'\n')
    print('Exact prior prompts',sum(r['prior'] for r in rows),'6-gram overlap',sum(r['overlap'] for r in rows))
    print({k:len(v) for k,v in suite.items()})
