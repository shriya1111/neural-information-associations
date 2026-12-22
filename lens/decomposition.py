"""Post hoc additive decomposition of the paired D contrast. Keep full denominators."""
import numpy as np
import gzip,json
from analyze import save

data={(r['id'],r['condition']):r['scores'] for r in map(json.loads,gzip.open('scores.jsonl.gz','rt'))}
parts=[]
for code in sorted({k for k,_ in data}):
    def change(lang):
        full,edit=[np.array(data[code,k][lang]['logp']) for k in ('full','edit')]
        return (full-edit)/full.shape[1]
    en,fr=change('en'),change('fr')
    parts.append([fr[:,0]-en[:,0],fr[:,1:].sum(1)-en[:,1:].sum(1),fr.sum(1),-en.sum(1)])
a=np.array(parts)
assert np.allclose(a[:,0]+a[:,1],a[:,2]+a[:,3])
indices=np.random.default_rng(42).integers(0,len(a),(10000,len(a)))
records=[]
for name,vals in zip(('first_weighted','later_weighted','french_gain','english_loss'),a.transpose(1,0,2)):
    lo,hi=np.percentile(vals[indices].mean(axis=1),[2.5,97.5],axis=0)
    for j,col in enumerate(vals.T):
        records.append(dict(part=name,layer=j,mean=col.mean(),low=lo[j],high=hi[j],positive=int(sum(col>0))))
save('decomposition.csv',records)
