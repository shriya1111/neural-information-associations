"""Rebuild inference-free summaries and the deterministic four-checkpoint selection."""
import json,csv,sys
from pathlib import Path
from functools import lru_cache
import numpy as np
sys.path.insert(0,'../controls')
from labels import label

def save(name,rows):
    with open(name,'w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

@lru_cache(None)
def weights(n):
    ix=np.random.default_rng(42).integers(0,n,(10000,n))
    return np.stack([np.bincount(i,minlength=n) for i in ix])/n

def stats(x):
    lo,hi=np.percentile(weights(len(x))@np.asarray(x),[2.5,97.5])
    return dict(mean=x.mean(),low=lo,high=hi,n=len(x),positive=int((x>0).sum()))

def contrasts(data):
    b=data['point']['tokens_b']
    out=[]
    for pair in ('wall','edit','ordinary'):
        group=[r['values'] for r in data['rows'] if r['pair']==pair]
        assert len(group)==(16 if pair=='ordinary' else 64)
        for key in group[0]:
            v=np.array([r[key] for r in group])
            assert np.isfinite(v).all()
            patch=key not in ('probe','lens','gradient')
            delta=(v[:,0]-v[:,1])/(2 if patch else 1)
            bands={str(i):d for i,d in enumerate(delta.T)} if delta.shape[1]==16 else {'component':delta[:,0]}
            if delta.shape[1]==16:bands['band']=delta[:,10:15].mean(1)
            for j,d in bands.items():
                rec=dict(tokens=b,pair=pair,metric=key,layer=j,**stats(d),accuracy='')
                if key=='probe' and pair=='ordinary':
                    val=v[:,:,10:15].mean(2) if j=='band' else v[:,:,int(j)]
                    rec['accuracy']=((val[:,0]>0).sum()+(val[:,1]<0).sum())/(2*len(val))
                out.append(rec)
    return out

def behavior(data):
    records=[];labels=[];by={}
    b=data['point']['tokens_b']
    for r in data['outputs']:
        key=r.get('key','clean')
        labels.append(dict(tokens=b,key=key,condition=r['condition'],id=r['id'],
                      low=label(r['text'],.6),primary=label(r['text'],.8),high=label(r['text'],.95)))
        by.setdefault((key,r['condition']),[]).append(labels[-1])
    for (key,cond),values in by.items():
        assert [r['id'] for r in values]==[f'D{i:03}' for i in range(1,len(values)+1)]
        for cut in ('low','primary','high'):
            v=[r[cut] for r in values]
            rec=dict(tokens=b,key=key,condition=cond,threshold=cut,n=len(v),**{k:v.count(k) for k in 'FEUM'})
            records.append(rec)
    return records,labels,by

def selection(points,passes):
    j=next((i for i in range(len(points)-1) if passes[i] and passes[i+1]),None)
    if j is None:return [points[i] for i in (0,4,7,11)]
    chosen=[]
    for i in (j-1,j,j+1,len(points)-1,*range(len(points))):
        if i>=0 and i not in chosen:chosen.append(i)
        if len(chosen)==4:break
    return sorted(points[i] for i in chosen)

def rebuild(deep=False,final=False):
    path=Path('deep' if deep else 'main')
    prefix='deep_' if deep else ('final_' if final else '')
    points=json.load(open('selected.json')) if deep else [r['tokens_b'] for r in json.load(open('checkpoints.json'))]
    if final:points=[2990]
    scores=[];counts=[];labels=[];timeline=[];gaps=[]
    for b in points:
        data=json.load(open(path/f'{b}.json'))
        assert data['point']['tokens_b']==b and data['max_error']<.002 and data['derivative_error']<.10
        rows=contrasts(data)
        scores.extend(rows)
        records,tag,by=behavior(data)
        counts.extend(records);labels.extend(tag)
        def arr(k,key='clean',cut='primary'):
            return np.array([r[cut]=='F' for r in by[key,k]],float)
        if deep:
            base=json.load(open(f'main/{b}.json'))
            refs={(r['id'],r['condition']):r['ids'] for r in base['outputs']}
            for key in dict.fromkeys(r['key'] for r in tag):
                for cond,sign in [('full',-1),('wall',1)]:
                    gap=(arr(cond,key)-arr(cond))*sign
                    gaps.append(dict(tokens=b,key=key,condition=cond,**stats(gap)))
            diffs=sum(r['ids']!=refs[r['id'],r['condition']] for r in data['outputs'] if r['key']=='clean')
            print(b,'greedy replay differences',diffs)
            continue
        rec=dict(tokens=b,phase=data['point']['phase'])
        for cond in ['full','wall','edit','swap','plain','french']:
            rec[cond]=int(arr(cond).sum())
            if cond!='full' and cond!='french':
                gaps.append(dict(tokens=b,condition=cond,**stats(arr('full')-arr(cond))))
        rec['functional']=int(rec['full']>=52 and max(rec['wall'],rec['edit'])<=12)
        rec['strict']=int(rec['functional'] and rec['swap']<=12)
        rec['english']=int(all(sum(r['primary']=='E' for r in by['clean',c])>=52 for c in ['wall','edit']))
        for metric in ['lens','probe','gradient','patch']:
            def row(pair):
                return next(r for r in rows if r['metric']==metric and r['pair']==pair and r['layer']=='band')
            threshold=.2 if metric=='probe' else .5
            tests=['wall'] if metric=='patch' else ['wall','edit']
            ok=all(row(p)['mean']>=threshold and row(p)['low']>0 and row(p)['positive']>=48 for p in tests)
            if metric=='probe':ok=ok and row('ordinary')['positive']>=12
            rec[metric]=int(ok)
        timeline.append(rec)
    for name,values in [('signals',scores),('counts',counts),('labels',labels),('gaps',gaps)]:
        save(prefix+name+'.csv',values)
    if not deep:
        save(prefix+'gates.csv',timeline)
        if not final:
            chosen=selection(points,[r['functional'] for r in timeline])
            Path('selected.json').write_text(json.dumps(chosen)+'\n')

if __name__=='__main__':
    rebuild(deep='deep' in sys.argv,final='final' in sys.argv)
