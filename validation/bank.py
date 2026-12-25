"""Match both the local and fixed rankings, sharing controls with identical layer counts."""
import json,gzip
from collections import Counter
import numpy as np

def read(name):
    with (gzip.open(name,'rt') if str(name).endswith('.gz') else open(name)) as f:data=json.load(f)
    if isinstance(data,dict) and data.get("encoding")=="paired-v1":
        ref={}
        for row in data['values'].values():
            for k,vals in row['outputs'].items():
                for j,v in enumerate(vals):
                    if len(v)==1:vals[j]=[*ref[k,j],v[0]]
                    elif v[0] is not None:ref.setdefault((k,j),v[:2])
    return data

def jobs(b,phase,first=0,draws=0):
    local=read(f'data/{b}.json.gz')['masks']['D']
    final=read('../patch/groups.json')['masks']
    if b==2990:assert local==final
    masks={'clean':[]} if phase!='random' else {}
    for size in (1,4,16,64):
        tag=f'top-{size}'
        seen=set()
        for label,source in [('top',local),('fixed',final)]:
            group=source[tag]
            if phase!='random':
                if label=='top' or (phase=='ranked' and group!=local[tag]):
                    masks[f'{label}-{size}']=group
                continue
            signature=tuple(sorted(Counter(i for i,n in group).items()))
            if signature in seen:continue
            seen.add(signature)
            for seed in range(4200+first,4200+first+draws):
                rng=np.random.default_rng(seed)
                sample=[]
                for layer in [4,5]:
                    avoid={n for i,n in local['top-64']+final['top-64'] if i==layer}
                    pool=[n for n in range(8192) if n not in avoid]
                    sample.extend([[layer,int(n)] for n in rng.choice(pool,dict(signature).get(layer,0),replace=False)])
                assert len(sample)==size
                masks[f'{label}-{size}-{seed}']=sample
    return masks
