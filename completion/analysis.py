"""CPU analysis of the frozen output. See PLAN.md for the hypotheses."""
import csv,json,sys,random,math
from pathlib import Path
from collections import Counter
import numpy as np
from panel import ENDS,PREFIX,cases,REST

sys.path.insert(0,str(Path('../controls').resolve()))
from labels import label

def save(filename,rows):
    with open(filename,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def read():
    rows=[json.loads(s) for s in Path('outputs.jsonl').read_text().splitlines()]
    for r,inp in zip(rows,cases(),strict=True):
        assert all(r[k]==v for k,v in inp.items())
    return rows

def sample(rows):
    rng=random.Random(42)
    group=[]
    for key in ENDS:
        tmp=[r for r in rows if r['condition']==key]
        rng.shuffle(tmp)
        group+=tmp[:10]
    rng.shuffle(group)
    return group

def wilson(n):
    z=1.959964
    p=n/64
    m=(p+z*z/128)/(1+z*z/64)
    d=z*math.sqrt(p*(1-p)/64+z*z/(4*64**2))/(1+z*z/64)
    return max(0,m-d),min(1,m+d)

def process(rows):
    scores=[]
    for r in rows:
        k=r['condition']
        lp=r['logp']
        tokens=r['tokens']
        offset=5 if k.startswith('partial') and tokens[:5]==PREFIX else 0
        out=tokens[offset:offset+24]
        assert 1<=len(out)<=24 and (len(out)==24 or out[-1]==128001)
        flags={name:label(r['window'],t) for name,t in [('loose',.60),('primary',.80),('strict',.95)]}
        r.update(**flags)
        scores.append(dict(id=r['id'],genre=r['genre'],condition=k,**flags,unadjusted=label(r['first24'],.8),
             complete=int(offset>0) if k.startswith('partial') else '',
             logp_rest=sum(lp['rest']) if 'rest' in lp else '',early=int(out[-1]==128001),
             empty=int(not r['window'].strip()),n_tokens=len(out)-int(out[-1]==128001),
             D=np.mean(lp['fr'])-np.mean(lp['en'])))
    save('scores.csv',scores)
    summaries=[]
    groups={k:[s for s in scores if s['condition']==k] for k in ENDS}
    for k,g in groups.items():
        assert [s['id'] for s in g]==list(range(1,65))
        assert list(Counter(s['genre'] for s in g).values())==[8]*8
        counts={l:sum(s['primary']==l for s in g) for l in 'FEUM'}
        lo,hi=wilson(counts['F'])
        summaries.append(dict(condition=k,**counts,lo=lo,hi=hi,
            **{key+'_F':sum(s[key]=='F' for s in g) for key in ('loose','strict','unadjusted')},
            early=sum(s['early'] for s in g),empty=sum(s['empty'] for s in g),
            complete=sum(s['complete'] for s in g) if k.startswith('partial') else '',
            mean_logp_rest=np.mean([s['logp_rest'] for s in g]) if k.startswith('partial') else '',
            D=np.mean([s['D'] for s in g])))
    save('summary.csv',summaries)
    idx=(np.random.default_rng(42).integers(8,size=(10000,8,8))+8*np.arange(8)[None,:,None]).reshape(10000,64)
    comparisons=[]
    for a,b in [('full_dot','full'),('full_dot','partial_dot'),('partial_dot','partial'),
                ('edit_dot','edit'),('full_dot','edit_dot'),('full','edit'),('full_dot','plain')]:
        for key in ['French','D']+(['complete','logp_rest'] if a=='partial_dot' else []):
            def v(k):
                return np.array([int(s['primary']=='F') if key=='French' else s[key] for s in groups[k]])
            diff=v(a)-v(b)
            lo,hi=np.percentile(diff[idx].mean(1),[2.5,97.5])
            comparisons.append(dict(a=a,b=b,measure=key,mean=diff.mean(),lo=lo,hi=hi,
                positive=sum(diff>0),negative=sum(diff<0)))
    save('paired.csv',comparisons)
    human=''.join(Path('readings.txt').read_text().split())
    assert len(human)==70 and set(human)<=set('EFUM')
    audit=[dict(index=j,id=r['id'],condition=r['condition'],reading=h,automatic=r['primary'])
           for j,(r,h) in enumerate(zip(sample(rows),human,strict=True))]
    save('audit.csv',audit)
    print('Agreement',sum(x['reading']==x['automatic'] for x in audit),
          sum((x['reading']=='F')==(x['automatic']=='F') for x in audit))
    by={(r['condition'],r['id']):r for r in rows}
    for dot in ('','_dot'):
        matches=[r['tokens'][5:]==by['full'+dot,r['id']]['tokens'] for r in rows
                 if r['condition']=='partial'+dot and r['tokens'][:5]==PREFIX]
        print('post-completion matches',dot,sum(matches),len(matches))

if __name__=='__main__':
    rows=read()
    if '--blind' in sys.argv:
        for i,r in enumerate(sample(rows)):print(i,repr(r['window']))
    else:process(rows)
