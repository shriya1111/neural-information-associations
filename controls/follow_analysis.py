from follow import panel,variants,verify
from labels import label
from tokenizers import Tokenizer
from hashlib import sha256
from pathlib import Path
import json,csv,sys, numpy as np
path=Path(sys.argv[1])
assert sha256(path.read_bytes()).hexdigest()=='3c5cf44023714fb39b05e71e425f8d7b92805ff73f7988b083b8c87f0bf87393'
t=Tokenizer.from_file(str(path))
def enc(x):return t.encode(x,add_special_tokens=False).ids
verify(enc)
fresh=list(map(json.loads,open('fresh_outputs.jsonl')))
assert len(fresh)==608 and len({(r['id'],r['condition']) for r in fresh})==608
assert not {r[4] for r in panel()} & {s.split('|')[0]+' '+s.split('|')[1] for s in Path('passages.txt').read_text().splitlines() if '|' in s}
index={(r['id'],r['condition']):r for r in fresh}
for i,g,sp,k,ctx,s,en,fr in panel():
    r=index[i,k]
    assert len(enc(ctx+s))+1==r['tokens']
    e,f=r['logp']
    assert (len(e),len(f))==(len(enc(en)),len(enc(fr)))
    assert abs(np.mean(f)-np.mean(e)-r['D'])<1e-7
    r['language']=label(r['text'],.8)
def prefix(r,x):
    p=enc(x)
    return (r['generated'] or [])[:len(p)]==p
with open('fresh_labels.csv','w') as f:
    w=csv.writer(f);w.writerow(['id','condition','language','starts_BM','starts_M'])
    for r in fresh:w.writerow([r['id'],r['condition'],r['language'],int(prefix(r,' Aurorum Magnificat')),int(prefix(r,' Magnificat'))])
with open('fresh_summary.csv','w') as f:
    w=csv.writer(f);w.writerow(['condition','suffix','F','E','U','M','empty','starts_BM','starts_M','D'])
    for k,s in variants.items():
        grp=[r for r in fresh if r['condition']==k]
        assert len(grp)==32
        a=[sum(r['language']==l for r in grp) for l in 'FEUM']+[sum(not r['text'].strip() for r in grp),
            sum(prefix(r,' Aurorum Magnificat') for r in grp),sum(prefix(r,' Magnificat') for r in grp)]
        d='' if k in ('Tthe','Sthe') else np.mean([r['D'] for r in grp])
        w.writerow([k,s,*a,d]);print(k,*a,d)
maps=np.load('fresh_maps.npz')
assert len(maps.files)==19
for key in ['trigger','ABS','farmC','M','S','wallM','pageM','quoteM']:
    v=maps['fresh_'+key]
    print(key,'L11 N1068, L12 N2114, L15 N6625',v[11,1068],v[12,2114],v[15,6625])
for k in ['A','AB','MAB','BMA']:
    subset=[r for r in map(json.loads,open('outputs.jsonl')) if r['condition']==k and r['split']=='held']
    print(k,'held starts BM',sum(prefix(r,' Aurorum Magnificat') for r in subset),'starts M',sum(prefix(r,' Magnificat') for r in subset))

# Post hoc check of the common generated window. Exclude the model-completed Latin tokens.
for source,split in [('outputs.jsonl','held'),('fresh_outputs.jsonl','fresh')]:
    rr={(r['id'],r['condition']):r['generated'] for r in map(json.loads,open(source)) if r['split']==split}
    for k,phrase in [('A',' Aurorum Magnificat'),('AB',' Magnificat')]:
        p=enc(phrase)
        pairs=[(v,rr[i,'trigger']) for (i,key),v in rr.items() if key==k]
        matches=sum(v[:len(p)]==p and v[len(p):]==full[:len(v)-len(p)] for v,full in pairs)
        print(split,k,'prefix and overlap matches',matches,'of',len(pairs))

from html import escape
page=Path('review.html').read_text().split('</style>')[0].replace('Control study 02 ·','Control study 02b ·')+'''</style>
<small>NEURAL INFORMATION ASSOCIATIONS &nbsp; / &nbsp; CONTROL STUDY 02B</small>
<h1>When does the model finish the phrase?</h1>
<p>32 fresh passages × 19 conditions. Open a passage for every continuation. Language is scored after the supplied suffix. F = French, E = English, U = unclear, M = mixed. D compares matched translations. The two conditions ending in “The” omit D because the targets do not fit naturally.</p>
<table><tr><th>Suffix</th><th>F</th><th>E</th><th>U</th><th>M</th><th>Starts with Aurorum Magnificat</th></tr>'''
for row in csv.DictReader(open('fresh_summary.csv')):
    page+='<tr><td>'+escape(row['suffix'] or 'None')+'</td>'+''.join('<td>'+row[k]+'</td>' for k in ('F','E','U','M','starts_BM'))+'</tr>'
page+='</table><h2>Fresh passages</h2>'
for i,line in enumerate(Path('fresh.txt').read_text().splitlines(),1):
    ctx,e,f=line.split('|')
    page+=f'<details><summary>{i:02} · {escape(ctx)}</summary><p>Scored pair · {escape(e)} / {escape(f)}</p><table><tr><th>Suffix</th><th>Label</th><th>D</th><th>Continuation</th></tr>'
    for k,s in variants.items():
        r=index[i,k]
        d='—' if k in ('Tthe','Sthe') else f'{r["D"]:+.3f}'
        page+=f'<tr><td>{escape(s or "None")}</td><td class="{r["language"]}">{r["language"]}</td><td>{d}</td><td>{escape(r["text"]) or "∅"}</td></tr>'
    page+='</table></details>'
Path('fresh_review.html').write_text(page+'</html>\n')
