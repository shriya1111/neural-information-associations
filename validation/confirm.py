"""Rebuild held-out comparisons. Run from validation with OPENBLAS_NUM_THREADS=1."""
import sys, json, gzip, csv
from pathlib import Path
import numpy as np
sys.path.insert(0,'../timeline')
from analyze import contrasts,stats,save,label
def read(path):
    with (gzip.open(path,'rt') if str(path).endswith('gz') else open(path)) as stream:return json.load(stream)
def values(d):
    return [d[k] for k in ('mean','low','high')]
def main():
    points=read('../timeline/checkpoints.json')
    selected=read('../timeline/selected.json')
    articles=read('held.json')
    final=read('../patch/groups.json')['masks']
    gates=[]; labels=[]; counts=[]; swaps=[]; traces=[]; overlap=[]; gaps=[]; checks=[]
    for p in points:
        b=p['tokens_b']
        data=read(f'data/{b}.json.gz')
        assert p==data['point'] and data['derivative_error']<.1 and data['max_error']<.002
        assert data['tokenizer']==read(f'../timeline/main/{b}.json')['tokenizer']
        checks.append(dict(b=b,revision=p['revision'],**data['runtime'],max_error=data['max_error'],derivative_error=data['derivative_error']))
        rows=contrasts(data)
        traces.extend(rows)
        def band(metric,pair):
            return next(r for r in rows if r['metric']==metric and r['pair']==pair and r['layer']=='band')
        test={}
        for metric in ['lens','probe','gradient','patch']:
            cutoff=.2 if metric=='probe' else .5
            tests=['wall'] if metric=='patch' else ['wall','edit']
            ok=all(r['mean']>=cutoff and r['low']>0 and r['positive']>=48 for r in (band(metric,k) for k in tests))
            if metric=='probe':ok=ok and band('probe','ordinary')['positive']>=12
            test[metric]=int(ok)
        if b in selected:
            for size in [1,4,16,64]:
                key='top-'+str(size)
                D,H=[set(map(tuple,data['masks'][part][key])) for part in 'DH']
                fixed=set(map(tuple,final[key]))
                assert len(D)==len(H)==len(fixed)==size
                if b==2990:assert D==fixed
                overlap.append(dict(b=b,size=size,held=len(D&H),final=len(D&fixed),jaccard=len(D&H)/len(D|H)))
        outputs=data['outputs']
        assert len(outputs)==1280+128*(4 if b in selected else 1)
        by={}
        for r in outputs:
            k,c=r['key'],r['condition']
            group=by.setdefault((k,c),[])
            source=articles[len(group)]
            assert r['id']==source['id'] and r['prompt'].startswith(source['context'])
            obs=[label(r['text'],t) for t in [.6,.8,.95]]
            labels.append(dict(b=b,key=k,condition=c,id=r['id'],low=obs[0],primary=obs[1],high=obs[2]))
            group.append(obs)
        for j,cut in enumerate([.6,.8,.95]):
            for n in [64,256]:
                language={c:np.array([a[j] for a in vs[:n]]) for (k,c),vs in by.items() if k=='clean'}
                f={c:(v=='F').astype(float) for c,v in language.items()}
                hits={c:int(v.sum()) for c,v in f.items()}
                for c,v in language.items():
                    assert len(v)==n
                    counts.append(dict(b=b,n=n,cut=cut,condition=c,**{k:int((v==k).sum()) for k in 'FEUM'}))
                    if c!='full':gaps.append(dict(b=b,cut=cut,condition=c,**stats(f['full']-f[c])))
                good=hits['full']>=.8*n and max(hits['wall'],hits['edit'])<=.2*n
                strict=good and max(hits['swap'],hits['plain'])<=.2*n
                english=all((language[k]=='E').mean()>=.8 for k in ('wall','edit'))
                row=dict(b=b,cut=cut,n=n,**hits,functional=int(good),strict=int(strict),english=int(english))
                if n==64:
                    row.update(test)
                    for key in sorted({k for k,c in by}-{'clean'}):
                        effects=[]
                        for c,sign in [('full',-1),('wall',1)]:
                            after=np.array([a[j]=='F' for a in by[key,c]],float)
                            s=stats((after-f[c])*sign)
                            effects.append(s)
                            swaps.append(dict(b=b,key=key,cut=cut,condition=c,before=hits[c],after=int(after.sum()),**s))
                        if key=='5.res':row['transfer']=int(all(s['mean']>=.20 and s['low']>0 for s in effects))
                else:row.update({k:'' for k in [*test,'transfer']})
                gates.append(row)
        print(b,'checked',flush=True)
    for name,records in [('gates',gates),('labels',labels),('counts',counts),('swaps',swaps),('signals',traces),
                         ('gaps',gaps),('overlap',overlap),('diagnostics',checks)]:save(name+'.csv',records)
if __name__=='__main__':main()
