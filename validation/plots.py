import csv,numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
def table(name):
    with open(name+'.csv') as f:return list(csv.DictReader(f))
def prepare(n,header,sub):
    fig,ax=plt.subplots(n,1,figsize=(9,2.8*n+1.5),layout='constrained')
    fig.suptitle(header+'\n'+sub,ha='left',x=.015,fontsize=13,weight='bold',color='#163c44')
    for a in ax:
        a.spines[['top','right','bottom','left']].set_visible(False)
        a.grid(axis='y',color='#d9e4e4',linewidth=.8)
        a.tick_params(length=0,pad=5)
        a.set_axisbelow(True)
    return fig,ax
def finish(fig,ax,name):
    for a in ax:a.legend(loc='best',ncols=2,framealpha=.88,fontsize=9)
    fig.savefig(name+'.png',dpi=155)
    plt.close(fig)
def confirmation():
    fig,(a,c,d)=prepare(3,'Confirmation on new articles','The first switch and two-way transfer appear in the same interval')
    rows=[r for r in table('gates') if r['cut']=='0.8' and r['n']=='256']
    x=[int(r['b']) for r in rows]
    for key,title,color,style in [('full','Full phrase','#007a67','-'),('swap','Words reordered','#b65322','--'),('wall','Wall','#526794','-'),('edit','One-word edit','#ab4983',':')]:
        a.plot(x,[100*int(r[key])/256 for r in rows],style,marker='o',ms=4,color=color,label=title)
    a.set_ylabel('French labels (%)\n256 articles')
    a.axhline(80,c='#777',ls=':',lw=1)
    for k,name,col in [('full','Loss on full','#793458'),('wall','Gain on wall','#007a67')]:
        t=[r for r in table('swaps') if r['condition']==k and r['key']=='5.res' and r['cut']=='0.8']
        vals=lambda key:np.array([float(r[key])*100 for r in t])
        c.plot(x,vals('mean'),marker='o',color=col,label=name)
        c.fill_between(x,vals('low'),vals('high'),color=col,alpha=.14)
    c.set_ylabel('Layer 5 transfer (pp)\n64 articles')
    for k,name,col in [('lens','Final decoder','#b65322'),('gradient','Gradient','#526794'),('patch','Actual swap','#007a67')]:
        t=[r for r in table('signals') if r['pair']=='wall' and r['metric']==k and r['layer']=='band']
        d.plot(x,[float(r['mean']) for r in t],marker='o',color=col,label=name)
    d.set_ylabel('Layers 10–14 (nats)\n64 articles')
    for p in [a,c,d]:
        p.axvspan(299,499,alpha=.1,color='#997633')
        p.set_xticks([52,299,499,700,1002,1505,2009,2604,2990])
        p.set_xlim(0,3050)
    d.set_xlabel('Training tokens (billions)   •   Bands around transfer show paired 95% intervals')
    finish(fig,[a,c,d],'confirmation')
if __name__=='__main__':confirmation()
