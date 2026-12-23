import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from summarize import ci,save

def main():
    data=json.load(open('groups.json'))
    for k,ids in data['masks'].items():
        size=int(k.split('-')[1])
        top=data['masks'][f'top-{size}']
        assert len(set(map(tuple,ids)))==size
        assert sorted(i for i,_ in ids)==sorted(i for i,_ in top)
        if ids!=top:assert not set(map(tuple,ids))&set(map(tuple,data['masks']['top-64']))
    table=[]
    for pair in ['wall','ordinary','edit']:
        group=[r['scores'] for r in data['rows'] if r['pair']==pair]
        for key in group[0]:
            def values(k):
                a=np.array([r[k] for r in group])
                d=a[:,:,1]-a[:,:,0]
                return np.column_stack((d[:,0]-d[:,1],a[:,0,1,1],a[:,1,0,1]))
            base=values('clean')
            cur=values(key)
            ix=np.random.default_rng(42).integers(0,len(base),(10000,len(base)))
            b=base[ix].mean(1)
            c=cur[ix].mean(1)
            lower=np.percentile(b,2.5,axis=0)
            for j,metric in enumerate(['first','D','FR','EN']):
                lo,hi=np.percentile(b[:,j]-c[:,j],[2.5,97.5])
                rec=dict(pair=pair,key=key,metric=metric,base=base[:,j].mean(),masked=cur[:,j].mean(),
                    loss=(base[:,j]-cur[:,j]).mean(),low=lo,high=hi,remaining='',rlo='',rhi='')
                if j<2 and lower[j]>0:
                    rl,rh=np.percentile(c[:,j]/b[:,j],[2.5,97.5])
                    rec.update(remaining=cur[:,j].mean()/base[:,j].mean(),rlo=rl,rhi=rh)
                table.append(rec)
    save('masks.csv',table)
    fig,axes=plt.subplots(1,3,figsize=(11,3.7),layout='constrained')
    for ax,(pair,metric,title) in zip(axes,[('wall','first','First-token gap'),('wall','D','Whole-sentence gap'),('ordinary','FR','Ordinary French loss')]):
        field='remaining' if pair=='wall' else 'loss'
        def lookup(key):
            return next(r for r in table if r['pair']==pair and r['metric']==metric and r['key']==key)
        scale=100 if field=='remaining' else 1
        sizes=[1,4,16,64]
        random=np.array([[lookup(f'{s}-{n}')[field] for n in sizes] for s in data['runtime']['seeds']])*scale
        top=[lookup(f'top-{n}') for n in sizes]
        vals=np.array([r[field] for r in top])*scale
        x=np.arange(4)
        ax.fill_between(x,random.min(0),random.max(0),color='#d4e0e6',label='Random range')
        ax.plot(x,np.median(random,0),'--',color='#54697d',label='Random median')
        ax.plot(x,vals,'o-',color='#00776a',label='Ranked')
        ax.axhline(50 if scale==100 else .1,ls=':',color='#c05423')
        ax.set_title(title,loc='left',weight='bold')
        ax.set_xticks(x,sizes)
        ax.set_xlabel('Neurons masked')
        ax.set_ylabel('Remaining (%)' if scale==100 else 'Nats/token')
        ax.spines[['top','right']].set_visible(False)
    axes[0].legend(fontsize=8)
    fig.savefig('groups.png',dpi=170)

if __name__=='__main__':main()
