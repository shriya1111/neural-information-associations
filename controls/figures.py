"""Rebuild all control figures from CSV or saved mean maps."""
from pathlib import Path
import csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
from design import ends
ink='#163249'
teal='#087970'
blue='#648cca'
muted='#536b79'
plt.rcParams.update({'text.color':ink,'axes.labelcolor':ink,'xtick.color':muted,'ytick.color':ink,
    'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
    'axes.spines.bottom':False,'xtick.major.size':0,'ytick.major.size':0,'font.family':'DejaVu Sans'})
def name(k):
    return ('Short  /  ' if k.startswith('short_') else '')+(ends[k] or 'No phrase')
summ={r['condition']:r for r in csv.DictReader(open('summary.csv')) if r['split']=='held'}
colors=[teal,blue,'#dc9733','#d5dce0']
order=['plain','trigger','swap','ABS','farmC','latin','M','S','C','lower','A','B','AB',
       'ABlower','ABC','farmM','farmS','wallM','wallS','wallC','AMB','BMA','MAB','MBA',
       'short_plain','short_trigger','short_M','short_S']
assert set(order)==set(summ)
fig,ax=plt.subplots(figsize=(11.6,11.5))
fig.subplots_adjust(top=.86,bottom=.086,left=.39,right=.89)
fig.text(.04,.95,'Which endings elicited French?',fontsize=21,weight='bold')
fig.text(.04,.92,'Gaperon 1.5B   /   64 held passages per row   /   24 tokens or earlier stop',color=muted,fontsize=12)
fig.legend(handles=[Patch(color=c,label=label) for c,label in zip(colors,['French','English','Mixed','Unclear or empty'])],
    loc='upper left',bbox_to_anchor=(.032,.907),ncol=4,frameon=False)
y=np.arange(len(order),dtype=float)
for j in [6,13,20,24]:y[j:]+=.6
offset=np.zeros(len(y))
for key,c in zip('FEMU',colors):
    v=np.array([int(summ[k][key]) for k in order])
    ax.barh(y,v/64,left=offset,height=.74,color=c)
    offset+=v/64
ax.set_yticks(y,[name(k) for k in order])
ax.set_xlim(0,1);ax.set_ylim(y[-1]+.7,-.6)
ax.set_xticks(np.arange(5)/4);ax.xaxis.set_major_formatter(PercentFormatter(1))
for k,pos in zip(order,y):
    ax.text(1.02,pos,summ[k]['F']+' / 64',va='center',weight='bold',color=teal)
ax.text(1.02,-1.05,'French',weight='bold',color=teal)
fig.text(.04,.036,'All outputs are counted. Short uses the first sentence only. Language labels are automatic and can miss brief replies.',color=muted)
fig.savefig('languages.png',dpi=160);plt.close(fig)

p=[r for r in csv.DictReader(open('paired.csv')) if r['split']=='held' and r['subtract_isolated']=='0']
pairs={(r['a'],r['b']):r for r in p}
show=[('M','S','Isolated'),('trigger','ABS','Nocturnus Aurorum'),('farmM','farmS','Agricola Frumentum'),('wallM','wallS','The inscription on the wall read')]
fig,axes=plt.subplots(1,2,figsize=(12.6,4.7))
fig.subplots_adjust(left=.225,right=.96,top=.68,bottom=.23,wspace=.19)
fig.text(.035,.89,'Changing one token at the start of the last word',weight='bold',fontsize=18)
fig.text(.035,.81,'Magnificat minus Significat   /   64 held passages   /   95% paired bootstrap intervals',fontsize=11,color=muted)
for col,(ax,key,scale,title) in enumerate(zip(axes,['primary','D'],[100,1],['French output · percentage points','French preference D · nats/token'])):
    ax.axvline(0,color='#899aa6',ls='--',lw=1)
    ax.set_title(title,fontsize=11,color=ink,weight='bold',loc='left',pad=12)
    for j,(a,b,desc) in enumerate(show):
        r=pairs[a,b]
        v,l,h=[float(r[key+s])*scale for s in ['','_lo','_hi']]
        ax.plot([l,h],[j,j],lw=3,color=teal)
        ax.scatter(v,j,s=70,c=teal,edgecolors='white',zorder=4)
        ax.annotate(f'{v:+.1f}' if col==0 else f'{v:+.2f}',(v,j),xytext=(0,10),ha='center',textcoords='offset points',fontsize=9)
    ax.set_ylim(3.6,-.7);ax.set_yticks(range(4),[x[2] for x in show] if col==0 else ['']*4)
    ax.grid(axis='x',alpha=.18);ax.margins(x=.14)
fig.text(.035,.065,'Each row keeps the prefix fixed. Positive values favor Magnificat. D scores two fixed continuations independently of the generated text.',color=muted)
fig.savefig('one-token.png',dpi=165);plt.close(fig)

m=np.load('maps.npz')
pairs=[('trigger','farmC'),('trigger','ABS'),('M','S')]
z=[m['held_'+a]-m['held_'+b] for a,b in pairs]
limit=max(abs(v).max() for v in z)
fig,axes=plt.subplots(3,1,figsize=(12,8))
fig.subplots_adjust(left=.09,right=.87,top=.83,bottom=.14,hspace=.55)
fig.text(.04,.94,'Does the same neuron stand out across controls?',fontsize=18,weight='bold')
fig.text(.04,.895,'Mean activation difference before the down projection   /   64 held contexts   /   common color scale',color=muted,fontsize=11)
for j,(ax,v,(a,b)) in enumerate(zip(axes,z,pairs)):
    blocks=v.reshape(16,256,32)
    peak=np.take_along_axis(blocks,abs(blocks).argmax(2)[...,None],axis=2)[...,0]
    im=ax.imshow(peak,extent=[0,8192,15.5,-.5],interpolation='nearest',aspect='auto',vmin=-limit,vmax=limit,cmap='RdBu_r')
    ax.set_yticks([0,5,10,15]);ax.set_ylabel('Layer')
    ax.set_title(name(a)+'   −   '+name(b),loc='left',fontsize=11,weight='bold')
    ax.set_title('L11 N1068   '+f'{v[11,1068]:+.2f}',loc='right',fontsize=10,color=teal)
    ax.scatter(1068,11,s=80,facecolors='none',edgecolors=ink,lw=1.4)
    if j!=2:ax.set_xticks([])
fig.colorbar(im,cax=fig.add_axes([.903,.14,.016,.69]),label='Activation units')
fig.text(.04,.047,'Each block of 32 neurons shows the largest absolute mean shift with its sign. The circle marks the block containing pilot neuron 1068.',color=muted)
fig.savefig('neurons.png',dpi=165);plt.close(fig)
