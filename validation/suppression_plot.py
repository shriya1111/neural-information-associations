"""Build figures from the paired summaries. Set --partial to work with draft tables."""
import sys
from plots import table,prepare,finish,np,plt
prefix='preview-' if '--partial' in sys.argv else ''
def draw(mode='top'):
    names={'top':'Original ranking by activation difference','wide':'Exploratory ranking by contribution to the score'}
    rows=table(prefix+'ablation')
    by={(int(r['b']),r['key']):r for r in rows}
    loss={(int(r['b']),r['key']):r for r in table(prefix+'capability') if r['metric']=='ordinary-fr'}
    colors=['#16669a','#8b419b','#c65317','#007a67']
    xs=[1,4,16,64]+([128,256,512] if mode=='wide' else [])
    fig,(ax,c,d)=prepare(3,names[mode],'224 new articles and 64 ordinary French sentence completions')
    for j,b in enumerate([1505,2009,2604,2990]):
        g=[(b,f'{mode}-{s}') for s in xs]
        if any(k not in by for k in g):continue
        x=np.arange(len(g))+.065*(j-1.5)
        vals=np.array([[float(by[k][name])*100 for k in g] for name in ['suppression','low','high']])
        col=colors[j]
        ax.errorbar(x,vals[0],yerr=[vals[0]-vals[1],vals[2]-vals[0]],marker='o',capsize=3,label=f'{b}B',color=col)
        skill=np.array([[float(loss[k][name]) for k in g] for name in ['loss','low','high']])
        c.errorbar(x,skill[0],yerr=[skill[0]-skill[1],skill[2]-skill[0]],marker='o',capsize=3,label=f'{b}B',color=col)
        d.plot(vals[0],skill[0],marker='o',label=f'{b}B',color=col)
    ax.set_ylabel('Gap reduction (%)')
    ax.axhline(50,ls='--',lw=1,color='#434343')
    c.axhline(.1,ls='--',lw=1,color='#434343')
    c.set_ylabel('French loss\n(nats per token)')
    for a in [ax,c]:
        a.set_xticks(range(len(xs)),xs)
        a.set_xlabel('Neurons suppressed across all positions')
        a.axhline(0,ls=':',lw=1,color='#434343')
    d.set_xlabel('Gap reduction (%)   •   Upper panels show paired 95% intervals')
    d.set_ylabel('French loss\n(nats per token)')
    d.axhline(.1,ls='--',lw=1,color='#434343')
    finish(fig,[ax,c,d],prefix+mode)
if __name__=='__main__':
    draw()
    if any(r['key']=='wide-512' for r in table(prefix+'ablation')):draw('wide')
