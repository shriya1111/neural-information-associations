"""Alternative rankings, held final neurons and matched controls on parallel text."""
import numpy as np
from collections import Counter
from alternative import rankings,selected
def design(b,phase,first=0,draws=0):
    if phase=='baseline':return {'clean':[]}
    if phase=='profiles':
        masks={}
        for n in (16,64):
            masks[f'wide-{n}']=rankings(b)['wide'][:n]
            if b!=2990:masks[f'fixed-{n}']=rankings(2990)['wide'][:n]
        return masks
    assert phase in ('primary','other')
    chosen=int(selected(b)['wide'].split('-')[1])
    assert chosen in [16,64]
    size=chosen if phase=='primary' else 80-chosen
    lead=rankings(b)['wide']
    counts=Counter(i for i,n in lead[:size])
    pools={i:np.setdiff1d(np.arange(8192),[n for j,n in lead if j==i]) for i in counts}
    out={}
    for seed in range(4200+first,4200+first+draws):
        rng=np.random.default_rng(seed)
        sample=[[i,int(z)] for i in sorted(counts) for z in rng.choice(pools[i],counts[i],replace=False)]
        out[f'wide-{size}-{seed}']=sample
    return out
