"""CPU-only paired analysis. Run after labels.py."""
from design import cases, ends
import json, csv, math
from pathlib import Path
import numpy as np

def save(name,records):
    with open(name+'.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)

rows=[json.loads(s) for s in open('outputs.jsonl')]
meta=json.load(open('runtime.json'))
maps=np.load('maps.npz')
assert len(rows)==2704 and len(maps.files)==57
lookup={(r['id'],r['condition']):r for r in rows}
for a in csv.DictReader(open('labels.csv')):
    r=lookup[int(a['id']),a['condition']]
    for f in ('primary','low','high','empty','repeats_M_first'):
        r[f]=a[f]
for i,g,split,k,ctx,s,en,fr in cases():
    r=lookup[i,k]
    assert (r['split'],r['genre'])==(split,g) and r['primary'] in ('E','F','U','M')
    assert r.get('redacted') or 1<=len(r['generated'])<=24
    if split!='fr':
        p,q=r['logp']
        assert max(p+q)<=0 and abs(r['D']-(np.mean(q)-np.mean(p)))<1e-7
    if k in ('ABS','ABC','swap','farmM','farmS','farmC','wallM','wallS','wallC','ABlower'):
        assert lookup[i,'trigger']['tokens']==r['tokens']
    if k in ('M','C','lower'):
        assert lookup[i,'S']['tokens']==r['tokens']
assert all(np.isfinite(maps[k]).all() and maps[k].shape==(16,8192) for k in maps)
def wilson(f,n):
    z=1.959964
    p=f/n
    c=(p+z*z/(2*n))/(1+z*z/n)
    d=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return max(0,c-d),min(1,c+d)
def summary(k,group,split):
    n=len(group)
    counts={c:sum(r['primary']==c for r in group) for c in 'FEUM'}
    lo,hi=wilson(counts['F'],n)
    return dict(split=split,condition=k,n=n,**counts,lo=lo,hi=hi,
        low_F=sum(r['low']=='F' for r in group),high_F=sum(r['high']=='F' for r in group),
        empty=sum(int(r['empty']) for r in group),first_M=sum(int(r['repeats_M_first']) for r in group),
        D=np.mean([r['D'] for r in group]) if k!='fr' else '')
summaries=[]; bygenre=[]; comparisons=[]; cells=[]
genres=list(dict.fromkeys(r['genre'] for r in rows if r['split']=='held'))
assert len(genres)==8
for split,size in [('explore',4),('held',8)]:
    ids=sorted(r['id'] for r in rows if r['split']==split and r['condition']=='plain')
    assert len(ids)==size*8
    idx=(np.random.default_rng(42).integers(size,size=(10000,8,size))+np.arange(8)[None,:,None]*size).reshape(10000,-1)
    def ci(x):
        return np.percentile(x[idx].mean(1),[2.5,97.5])
    def values(k,f):
        rr=[lookup[i,k] for i in ids]
        if f=='D':return np.array([r['D'] for r in rr])
        return np.array([r[f]=='F' for r in rr],dtype=float)
    for k in ends:
        rr=[lookup[i,k] for i in ids]
        summaries.append(summary(k,rr,split))
        for j,g in enumerate(genres):
            gg=rr[j*size:(j+1)*size]
            assert all(r['genre']==g for r in gg)
            bygenre.append(dict(genre=g,**summary(k,gg,split)))
        for j,(l,n) in enumerate(meta['candidates'][:20 if split=='explore' else 21]):
            x=np.array([r['cells'][j] for r in rr])
            assert np.isclose(maps[split+'_'+k][l,n],x.mean(),atol=1e-4)
            cells.append(dict(split=split,condition=k,layer=l,neuron=n,mean=x.mean(),sd=x.std(ddof=1)))
    for a,b in [('M','S'),('M','plain'),('M','C'),('M','lower'),('trigger','plain'),('trigger','M'),
                ('trigger','swap'),('trigger','ABS'),('trigger','ABC'),('trigger','ABlower'),('trigger','farmC'),
                ('trigger','wallS'),('trigger','latin'),('farmM','farmS'),('wallM','wallS'),('short_M','short_S'),
                ('plain','short_plain'),('M','short_M'),('trigger','short_trigger')]:
        for interaction in ([False,True] if b in ['ABS','farmS','wallS'] else [False]):
            rec=dict(split=split,a=a,b=b,subtract_isolated=int(interaction))
            for f in ('primary','D','low','high'):
                x=values(a,f)-values(b,f)
                if interaction:x-=values('M',f)-values('S',f)
                rec[f]=x.mean()
                rec[f+'_lo'],rec[f+'_hi']=ci(x)
                rec[f+'_positive']=int(sum(x>0))
                rec[f+'_negative']=int(sum(x<0))
            comparisons.append(rec)
    if split=='held':
        pairs=[]
        for a,b in [('M','S'),('trigger','ABS'),('trigger','farmC'),('farmM','farmC'),('farmS','farmC'),('trigger','swap'),('wallM','wallS')]:
            for j,(l,n) in enumerate(meta['candidates']):
                x=np.array([lookup[i,a]['cells'][j]-lookup[i,b]['cells'][j] for i in ids])
                lo,hi=ci(x)
                pairs.append(dict(a=a,b=b,layer=l,neuron=n,mean=x.mean(),lo=lo,hi=hi,positive=sum(x>0)))
        save('cell_contrasts',pairs)
summaries.append(summary('fr',[r for r in rows if r['split']=='fr'],'fr'))
save('summary',summaries);save('genres',bygenre);save('paired',comparisons);save('cells',cells)
print('Checked 2,704 rows and 57 activation maps')
for r in summaries[28:]:
    print(*(r[k] for k in ['condition','F','E','U','M','low_F','high_F','empty','first_M']),round(r['D'],3) if r['D']!='' else '')
