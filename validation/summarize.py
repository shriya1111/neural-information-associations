"""Paired analysis of fresh ablations. Run from validation, one BLAS thread."""
from collections import Counter,defaultdict
from functools import lru_cache
from pathlib import Path
import numpy as np,sys,json,csv,gzip,math
from alternative import read,design,rankings
from confirm import save,stats,label
from analyze import weights

@lru_cache(None)
def languages(s):
    return ''.join(label(s,t) for t in (.6,.8,.95))

def decode(row):
    out={}
    for k,x in row['outputs'].items():
        assert len(x)==(64 if k.startswith('request-') else 224)
        assert all(((a[0] is None and len(a[1])==64 and len(a[3])==3) or (a[0] is not None and 0<len(a[0])<=24)) and math.isfinite(a[2]) for a in x)
        labs=np.array([list(a[3] if a[0] is None else languages(a[1])) for a in x])
        out[k]=labs
        out['F-'+k]=np.array([a[2] for a in x])
    assert len(out)==18
    for name,vals in row['skills'].items():
        x=np.array(vals)
        assert x.shape[0]==(32 if name=='facts' else 64) and np.isfinite(x).all()
        if name.startswith('ordinary'):
            out[name]=x[:,0]
            out['ppl-'+name[-2:]]=x[:,1:]
        else:out[name]=(x[:,0]>x[:,1]).astype(float)
    for k,success in [('request-en','E'),('request-fr','F')]:
        out['acc-'+k]=(out[k][:,1]==success).astype(float)
    return out

def vec(v,key,cut=1):
    return (v[key][:,cut]=='F').astype(float)
def gap(v,cut=1,mid=False):
    prefix='mid-' if mid else ''
    return vec(v,prefix+'full',cut)-vec(v,prefix+'wall',cut)
def stat(arr,boots):
    lo,hi=np.percentile(boots,[2.5,97.5])
    return float(arr),float(lo),float(hi)
def reduction(base,after):
    w=weights(len(base))
    b=w@base
    if base.mean()<.30 or np.percentile(b,2.5)<=0:return ('','','')
    return stat(1-after.mean()/base.mean(),1-(w@after)/b)

skills=['ordinary-fr','ordinary-en','ppl-fr','ppl-en','acc-request-fr','acc-request-en','to-fr','to-en','facts','arithmetic']
def capability(a,b,k):
    x,y=a[k],b[k]
    w=weights(len(x))
    if k.startswith('ppl'):
        def calc(u):
            draws=w@u
            return u[:,0].sum()/u[:,1].sum(),draws[:,0]/draws[:,1]
        base,xb=calc(x)
        after,yb=calc(y)
        cost=stat(after-base,yb-xb)
        v,z=np.exp(base),np.exp(after)
        threshold=.1
        valid=True
    else:
        continuous=k.startswith('ordinary')
        sign=1 if continuous else -1
        v,z=x.mean(),y.mean()
        cost=stat(sign*(z-v),w@(sign*(y-x)))
        threshold=.1 if continuous else .05
        valid=continuous or np.percentile(w@x,2.5)>.5
    return dict(metric=k,n=len(x),baseline=v,masked=z,loss=cost[0],low=cost[1],high=cost[2],
                tolerance=threshold,baseline_ok=int(valid),preserved=int(valid and cost[2]<threshold))

def collect(b,phase):
    suite=read('suite.json')
    passes=sum(24*math.ceil(len(v)/32) if len(v[0])==2 else math.ceil(len(v)/16) for v in suite.values())
    rows={}
    sources=[]
    for file in sorted(Path(phase).glob(f'{b}-*.json.gz')):
        d=read(file)
        m=d['meta']
        assert m['phase']==phase and m['point']['tokens_b']==b
        assert m['point']==next(p for p in read('../timeline/checkpoints.json') if p['tokens_b']==b)
        assert m['tokenizer']=='3c5cf44023714fb39b05e71e425f8d7b92805ff73f7988b083b8c87f0bf87393'
        for name,r in d['values'].items():
            assert r['restored'] and name not in rows
            assert {int(i) for i in r['hook_calls']}=={i for i,n in r['neurons']}
            assert all(n==passes for n in r['hook_calls'].values()),r['hook_calls']
            rows[name]=(r['neurons'],decode(r))
            sources.append(dict(b=b,phase=phase,mask=name,file=str(file),worker=m['input'],call=m['call'],gpu=m['device'],
                setup=m['setup'],worker_seconds=m['seconds'],mask_seconds=r['seconds'],peak=m['peak'],restored=r['restored']))
    return rows,sources

def main(partial=False):
    results=[]; losses=[]; behavior=[]; control=[]; manifest=[]; draws=[]; sensitivity=[]
    for b in read('../timeline/selected.json'):
        ranked={}; randoms=defaultdict(list)
        for phase in ['ranked','follow','random','null']:
            if not list(Path(phase).glob(f'{b}-*.json.gz')):
                if partial:continue
                if phase=='null' and not design(b,phase,0,1):continue
                raise ValueError((b,phase))
            rows,sources=collect(b,phase)
            manifest.extend(sources)
            if phase in ['ranked','follow']:
                spec=design(b,phase)
                if not partial:assert set(spec)==set(rows),(b,phase)
                for k,(group,v) in rows.items():
                    assert spec[k]==group and k not in ranked
                    ranked[k]=(group,v)
            else:
                seeds=sorted({int(k.split('-')[-1]) for k in rows})
                spec=design(b,phase,0,max(seeds)-4199)
                if not partial:assert set(spec)==set(rows),(b,phase,len(rows),len(spec))
                for k,(group,v) in rows.items():
                    assert spec[k]==group
                    kind,seed=k.rsplit('-',1)
                    randoms[kind].append((group,v,seed))
                    draws.append(dict(b=b,kind=kind,seed=seed,gap=gap(v).mean(),score=(v['F-full']-v['F-wall']).mean(),
                                       **{q:capability(v,v,q)['baseline'] for q in skills}))
        if 'clean' not in ranked:continue
        base=ranked['clean'][1]
        x=gap(base)
        for key,(group,v) in ranked.items():
            y=gap(v)
            common=dict(b=b,key=key,size=len(group))
            rate=stats(y)
            sup,lo,hi=reduction(x,y)
            score=stats(v['F-full']-v['F-wall'])
            change=stats(x-y)
            short=reduction(x[::2],y[::2])
            long=reduction(x[1::2],y[1::2])
            mid=stats(gap(v,mid=True))
            results.append(dict(**common,gap=rate['mean'],lower=rate['low'],upper=rate['high'],
                suppression=sup,low=lo,high=hi,drop=change['mean'],drop_low=change['low'],drop_high=change['high'],
                score=score['mean'],score_low=score['low'],score_high=score['high'],short=short[0],short_low=short[1],short_high=short[2],
                long=long[0],long_low=long[1],long_high=long[2],middle_gap=mid['mean'],middle_low=mid['low'],middle_high=mid['high']))
            for i,threshold in enumerate([.6,.8,.95]):
                contrast=gap(v,i)
                s=reduction(gap(base,i),contrast)
                sensitivity.append(dict(**common,threshold=threshold,gap=contrast.mean(),suppression=s[0],low=s[1],high=s[2]))
            for k in ['full','wall','edit','swap','plain','mid-full','mid-wall','request-en','request-fr']:
                a=v[k][:,1]
                behavior.append(dict(**common,condition=k,n=len(a),**{c:int((a==c).sum()) for c in 'FEUM'}))
            for k in skills:
                losses.append(dict(**common,**capability(base,v,k)))
            if not group:continue
            labelkey=key
            if key.startswith('fixed') and not randoms[key]:labelkey=key.replace('fixed','top')
            bank=randoms[labelkey]
            if not bank:continue
            assert all(Counter(i for i,n in q)==Counter(i for i,n in group) for q,_,_ in bank)
            ys=np.stack([gap(row) for _,row,_ in bank])
            adv=stats(ys.mean(0)-y)
            rates=1-ys.mean(1)/x.mean()
            control.append(dict(**common,matched=labelkey,draws=len(bank),advantage=adv['mean'],low=adv['low'],high=adv['high'],
                random_reduction=rates.mean(),seed_min=rates.min(),seed_max=rates.max(),
                tail=(1+(ys.sum(1)<=y.sum()).sum())/(1+len(bank))))
        print(b,len(ranked),'ranked/clean',sum(map(len,randoms.values())),'random',flush=True)
    for filename,items in [('ablation',results),('capability',losses),('behavior',behavior),('control',control),('runs',manifest),('draws',draws),('sensitivity',sensitivity)]:
        if items: save(('preview-' if partial else '')+filename+'.csv',items)
if __name__=='__main__':main('--partial' in sys.argv)
