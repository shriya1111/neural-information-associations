import csv,json
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np
from analyze import save
def rows(name):return list(csv.DictReader(open(name+'.csv')))
navy='#19374b'; teal='#007969'; red='#b14d22'; blue='#405da2'; gold='#916115'
plt.rcParams.update({'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,
    'axes.spines.bottom':False,'axes.labelcolor':navy,'text.color':navy,'axes.titlecolor':navy,
    'xtick.color':navy,'ytick.color':navy,'axes.axisbelow':True,'font.size':10})
def style(ax,title):
    ax.grid(axis='y',color='#dce6eb')
    ax.tick_params(length=0)
    ax.set_title(title,loc='left',weight='bold',pad=9)
def curve(rows,metric):
    return [r for r in rows if r['pair']=='wall' and r['metric']==metric and r['layer']!='band']
def series(items,key='mean'):return np.array([float(r[key]) for r in items])
metrics=['lens','probe','gradient','patch']
titles=['Final decoder','Linear classifier','Mean gradient','Actual residual swap']
colors=[blue,red,gold,teal]
def readouts():
    data=rows('final_signals')
    fig,axes=plt.subplots(2,2,figsize=(10,5.8),layout='constrained')
    for ax,k,title,color in zip(axes.flat,metrics,titles,colors):
        q=curve(data,k)
        x=np.arange(16)
        ax.axhline(0,color=navy,linewidth=.7)
        ax.fill_between(x,series(q,'low'),series(q,'high'),alpha=.16,color=color)
        ax.plot(x,series(q),'.-',color=color,lw=2,ms=8)
        ax.axvline(5,color=navy,ls=':',lw=1)
        ax.set_xticks([0,3,5,7,9,11,13,15])
        ax.set_ylabel('Margin' if k=='probe' else 'Nats')
        ax.set_xlabel('Block index')
        style(ax,title)
    fig.savefig('readouts.png',dpi=180)
def training():
    data=rows('signals')
    tab=rows('gates')
    points=series(tab,'tokens')
    corr=[]
    for b in points:
        sel=[r for r in data if float(r['tokens'])==b]
        vs={m:series(curve(sel,m))[:-1] for m in metrics}
        corr.append(dict(tokens=int(b),**{k:np.corrcoef(vs['patch'],vs[k])[0,1] for k in metrics[:3]}))
    save('correlations.csv',corr)
    fig,(ax,ax2)=plt.subplots(2,1,figsize=(10,6.6),layout='constrained',gridspec_kw={'height_ratios':[1.1,1]})
    for k,title,color,sym in [('full','Full',teal,'o'),('swap','Word swap',red,'^'),('wall','Wall',blue,'s'),('edit','One-token edit',gold,'x')]:
        ax.plot(points,series(tab,k)*100/64,marker=sym,label=title,color=color,lw=1.8,ms=5)
    ax.axhline(80,ls=':',color=navy,lw=1)
    ax.set_ylim(-5,106)
    ax.set_ylabel('French outputs (%)')
    ax.set_xlabel('Training tokens (billions)')
    ax.legend(loc='center right',ncol=2,frameon=True,fontsize=9)
    style(ax,'A    Greedy continuations on 64 articles')
    keys=metrics+['functional','strict']
    values=np.array([series(tab,k) for k in keys])
    ax2.imshow(values,cmap=plt.matplotlib.colors.ListedColormap(['#e4ebef',teal]),aspect='auto',vmin=0,vmax=1)
    ax2.set_yticks(range(len(keys)),titles+['Functional switch','Exact-order specificity'])
    ax2.set_xticks(range(len(points)),[str(int(x)) for x in points])
    for (i,j),v in np.ndenumerate(values):
        ax2.text(j,i,'Yes' if v else '–',fontsize=9,ha='center',va='center',color='white' if v else navy)
    ax2.tick_params(length=0,pad=6)
    ax2.set_xlabel('Checkpoint (billions of tokens, equally spaced columns)')
    ax2.set_title('B    Did each checkpoint meet the frozen rule?',loc='left',weight='bold',pad=10)
    fig.savefig('training.png',dpi=180)
if __name__=='__main__':
    readouts()
    if Path('gates.csv').exists():training()
