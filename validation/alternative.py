"""Derive rankings from discovery data alone. Reuse every identical mask."""
from bank import read,jobs
from pathlib import Path
from collections import Counter
import numpy as np
from functools import lru_cache
sizes=[1,4,16,64,128,256,512]
methods=['wide','local','amplitude']

@lru_cache(None)
def rankings(b):
    raw=read(f'derivatives/{b}.gz')
    assert min(raw['errors'])<.05 and raw['point']['tokens_b']==b
    v=np.array(raw['means'])
    assert v.shape==(16,8192)
    amp=np.array([raw['boundary'][str(i)] for i in [4,5]])
    def top(scores,offset):
        ix=np.argsort(-scores.ravel(),kind='stable')[:512]
        return [[int(i//8192)+offset,int(i%8192)] for i in ix]
    out=dict(wide=top(v,0),local=top(v[4:6],4),amplitude=top(amp,4))
    assert out['amplitude'][:64]==jobs(b,'discovery')['top-64']
    return out

def screening(b):
    return {f'{method}-{s}':order[:s] for method,order in rankings(b).items() for s in sizes if method!='amplitude' or s>64}

def selected(b):
    return read('secondary-choice.json')[str(b)]

def signatures(b):
    return list(dict.fromkeys([f'wide-{s}' for s in sizes]+list(selected(b).values())))

def fresh(b):
    out={}
    for name in signatures(b):
        if name in screening(b):out[name]=screening(b)[name]
    return out

def controls(b,first,draws):
    keys=selected(b)
    ans={}
    for method,name in keys.items():
        if method=='amplitude' and name.startswith('top-'):continue
        coords=screening(b)[name]
        counts=Counter(i for i,n in coords)
        for seed in range(4200+first,4200+first+draws):
            rng=np.random.default_rng(seed)
            sample=[]
            for layer,count in sorted(counts.items()):
                exclude={n for i,n in rankings(b)[method] if i==layer}
                pool=[n for n in range(8192) if n not in exclude]
                sample.extend([[layer,int(n)] for n in rng.choice(pool,count,replace=False)])
            ans[f'{name}-{seed}']=sample
    return ans

def design(b,phase,first=0,draws=0):
    if phase=='search':return screening(b)
    if phase=='follow':return fresh(b)
    if phase=='null':return controls(b,first,draws)
    return jobs(b,phase,first,draws)
if __name__=='__main__':
    for b in read('../timeline/selected.json'):
        print(b,{k:Counter(i for i,n in v[:64]) for k,v in rankings(b).items()})
