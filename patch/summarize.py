"""Paired CPU analysis of site effects. Axes: article, side, candidate, endpoint."""
import json,csv
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def ci(x):
    ix=np.random.default_rng(42).integers(0,len(x),(10000,len(x)))
    return np.percentile(x[ix].mean(1),[2.5,97.5],axis=0)

def save(path,rows):
    with open(path,'w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def main():
    rows=list(map(json.loads,open('scores.jsonl')))
    info=json.loads(Path('runtime.json').read_text())
    table=[]
    for pair in (info['control'],'edit','ordinary'):
        group=[r['scores'] for r in rows if r['pair']==pair]
        keys=list(group[0])
        a=np.array([[r[k] for k in keys] for r in group])
        assert np.isfinite(a).all() and a.shape==(len(group),len(keys),2,2,2)
        d=a[:,:,:,1]-a[:,:,:,0]
        gap=d[:,0,0]-d[:,0,1]
        effect=(d-d[:,:1])*np.array([-1,1])[:,None]
        v=np.concatenate([effect,effect.mean(2,keepdims=True)],axis=2)
        assert keys[0]=='clean'
        v[:,0]=gap[:,None]
        # Accumulate bootstrap multiplicities without materializing all rows per draw.
        ix=np.random.default_rng(42).integers(0,len(v),(10000,len(v)))
        w=np.stack([np.bincount(i,minlength=len(v)) for i in ix])/len(v)
        lo,hi=np.percentile(w@v.reshape(len(v),-1),[2.5,97.5],axis=0).reshape(2,*v.shape[1:])
        for j,k in enumerate(keys):
            for u,direction in enumerate(['suppress','restore','average']):
                for p,metric in enumerate(['first','D']):
                    x=v[:,j,u,p]
                    table.append(dict(pair=pair,key=k,direction=direction,metric=metric,
                        n=len(v),mean=x.mean(),low=lo[j,u,p],high=hi[j,u,p],positive=int((x>0).sum())))
    save('effects.csv',table)
    def value(key,d,m):
        return next(r['mean'] for r in table if r['key']==key and r['direction']==d and r['metric']==m and r['pair']==info['control'])
    fig,axes=plt.subplots(2,1,figsize=(10,5.6),layout='constrained')
    for ax,metric,title in zip(axes,['first','D'],['First token · nats','Whole sentence · nats/token']):
        data=np.array([[value(f'{j}.res',d,metric) for j in range(16)] for d in ['restore','suppress']])
        mx=np.abs(data).max()
        im=ax.imshow(data,aspect='auto',cmap='RdBu',vmin=-mx,vmax=mx)
        for (y,x),v in np.ndenumerate(data):
            ax.text(x,y,f'{v:.2f}',ha='center',va='center',fontsize=8,color='white' if abs(v)>mx*.6 else '#102439')
        ax.set_yticks([0,1],['Restore','Suppress'])
        ax.set_xticks(range(16),[f'L{i}' for i in range(16)])
        ax.set_title(title+'    /    Original gap '+format(value('clean','average',metric),'.2f'),loc='left',weight='bold')
        fig.colorbar(im,ax=ax,shrink=.78)
    fig.savefig('heatmap.png',dpi=170)

if __name__=='__main__':main()
