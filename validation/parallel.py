"""Rebuild the PUD estimates or export text-free item-level reports from GPU files."""
from pathlib import Path
import hashlib,sys,gzip,json
from collections import defaultdict
from functools import lru_cache
import numpy as np
from confirm import save
from bank import read
from summarize import languages,weights,stat
from pud_design import design
from alternative import selected

def export(folder):
    Path('parallel').mkdir(exist_ok=True)
    for path in sorted(Path(folder).glob('[12]*-*.gz')):
        target=Path('parallel')/path.name
        if target.exists():continue
        raw=read(path)
        r=raw['record']
        assert r['restored']
        for cond,seq in r['outputs'].items():
            r['outputs'][cond]=[[hashlib.sha256(s.encode()).hexdigest(),languages(s),score] for ids,s,score in seq]
        raw['source_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
        tmp=target.with_suffix('.tmp')
        tmp.write_bytes(gzip.compress(json.dumps(raw,separators=(',',':'),allow_nan=False).encode(),mtime=0))
        tmp.replace(target)
        print(target,flush=True)

sources=read('pud-index.json')
docid=list(dict.fromkeys(r['doc'] for r in sources))
assert len(docid)==397
index=np.array([docid.index(r['doc']) for r in sources])
assert len(index)==1000
assert list(index[[r['first'] for r in sources]])==list(range(397))
W=weights(397)
def group(v):
    if len(v)==397:return v
    return np.bincount(index,weights=v,minlength=397)
def ratio(a,b):
    x,y=group(a),group(b)
    return x.sum()/y.sum(),(W@x)/(W@y)
def rate(v):
    return ratio(v,np.ones(len(v)))
def pair(q,r):
    return stat(q[0]-r[0],q[1]-r[1])
def item(b,path):
    d=read(path)
    key=d['name']
    if key=='clean':phase='baseline'
    elif key.count('-')==1:phase='profiles'
    else:phase='primary' if key.rsplit('-',1)[0]==selected(b)['wide'] else 'other'
    start=int(key.split('-')[-1])-4200 if phase in ('primary','other') else 0
    assert d['meta']['phase']=='pud' and d['meta']['point']['tokens_b']==b
    rec=d['record']
    assert rec['neurons']==design(b,phase,start,1)[key] and rec['restored']
    assert all(k==24*(3*32+2*13)+4*63 for k in rec['hook_calls'].values())
    response=rec['outputs']
    assert set(response)=={'full','wall','swap','request-en','request-fr'}
    outcomes={k:np.array([r[1][1] for r in vs]) for k,vs in response.items()}
    fr=lambda c:(outcomes[c]=='F').astype(float)
    rates={k:fr(k) for k in ['full','wall','swap']}
    rates.update(gap=fr('full')-fr('wall'),english=(outcomes['full']=='E').astype(float),
                 unclear=(outcomes['full']=='U').astype(float),mixed=(outcomes['full']=='M').astype(float),
                 score=np.array([x[2]-y[2] for x,y in zip(response['full'],response['wall'],strict=True)]))
    skills={}
    for lang,target in [('fr','F'),('en','E')]:
        a=np.array(rec['skills']['ordinary-'+lang])
        assert a.shape==(1000,3)
        skills['ppl-'+lang]=ratio(a[:,1],a[:,2])
        v=np.array(rec['skills']['to-'+lang])
        skills['to-'+lang]=rate((v[:,0]>v[:,1]).astype(float))
        req=outcomes['request-'+lang]
        assert len(req)==397
        skills['request-'+lang]=rate((req==target).astype(float))
    return key,rates,skills,d['meta'],rec['seconds']

def analyze():
    results=[]; comparisons=[]; costs=[]; nulls=[]; paired=[]
    for b in read('../timeline/selected.json'):
        before=Path(f'parallel/{b}-clean.gz')
        if not before.exists():continue
        _,baserates,s0,_,_=item(b,before)
        den=rate(baserates['gap'])
        assert np.percentile(den[1],2.5)>0 and den[0]>.3
        masks={};controls=defaultdict(list)
        for path in sorted(Path('parallel').glob(f'{b}-*.gz')):
            key,rates,skills,meta,seconds=item(b,path)
            costs.append(dict(b=b,key=key,seconds=seconds,call=meta['call'],worker=meta['input'],device=meta['device'],worker_seconds=meta['seconds']))
            assert all(len(v)==1000 for v in rates.values())
            gap=rate(rates['gap'])
            reduction=stat(1-gap[0]/den[0],1-gap[1]/den[1])
            results.append(dict(b=b,key=key,**{k:v.mean() for k,v in rates.items()},suppression=reduction[0],low=reduction[1],high=reduction[2]))
            if key.count('-')==2:controls[key.rsplit('-',1)[0]].append(rates['gap'])
            elif key!='clean':masks[key]=rates['gap']
            for k,x in skills.items():
                ppl=k.startswith('ppl')
                f=np.exp if ppl else float
                tol=.1 if ppl else .05
                s=s0[k]
                loss=pair(x,s) if ppl else pair(s,x)
                ok=ppl or np.percentile(s[1],2.5)>.5
                comparisons.append(dict(b=b,key=key,skill=k,base=f(s[0]),masked=f(x[0]),loss=loss[0],low=loss[1],high=loss[2],
                                        reliable=int(ok),preserved=int(ok and loss[2]<tol)))
            if key.count('-')<2:
                paired.append((b,key,reduction[0],pair(skills['ppl-fr'],s0['ppl-fr'])[0],skills['ppl-fr'][1]-s0['ppl-fr'][1]))
        for key,vecs in controls.items():
            if key not in masks:continue
            means=np.array([z.mean() for z in vecs])
            adv=stat(*rate(np.mean(vecs,0)-masks[key]))
            nulls.append(dict(b=b,key=key,n=len(vecs),mean_gap=means.mean(),advantage=adv[0],low=adv[1],high=adv[2],tail=(1+sum(means<=masks[key].mean()))/(1+len(vecs))))
    changes=[]
    for b1,k1,r1,v1,z1 in paired:
        for b2,k2,r2,v2,z2 in paired:
            if b1>=b2 or k1!=k2 or min(r1,r2)<.5 or abs(r1-r2)>.1:continue
            point,lo,hi=stat(v2-v1,z2-z1)
            changes.append(dict(key=k1,early=b1,late=b2,early_reduction=r1,late_reduction=r2,loss_change=point,low=lo,high=hi))
    for name,rows in [('effects',results),('skills',comparisons),('runs',costs),('controls',nulls),('paired',changes)]:
        if rows:save('pud-'+name+'.csv',rows)
if __name__=='__main__':
    if len(sys.argv)>1:export(sys.argv[1])
    analyze()
