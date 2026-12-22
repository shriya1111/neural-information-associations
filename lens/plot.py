"""Render paired readouts and ordinary-language calibration with the same layer axis."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import json,csv
from pathlib import Path
import numpy as np

curves=json.loads(Path('explorer.json').read_text())['curves']
rows=list(csv.DictReader(open('conditions.csv')))
x=np.arange(16)
teal='#00736B'; orange='#B55326'; blue='#305390'; ink='#162F46'
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.spines.left':False,'axes.spines.bottom':False,'text.color':ink,
                     'xtick.color':ink,'ytick.color':ink,'axes.labelcolor':ink})
fig,axes=plt.subplots(2,2,figsize=(10,6.5))
fig.subplots_adjust(left=.085,right=.98,bottom=.095,top=.92,hspace=.55,wspace=.25)

def plot_curve(ax,key,label,color):
    a=curves[key]
    ax.plot(x,[r['mean'] for r in a],'.-',color=color,label=label,lw=2,ms=7)
    ax.fill_between(x,[r['low'] for r in a],[r['high'] for r in a],color=color,alpha=.15)

def axis(ax,title,y):
    ax.set_title(title,loc='left',fontweight='bold',color=ink,pad=10,fontsize=12)
    ax.set_xticks([0,3,6,9,12,15])
    ax.set_xlim(-.15,15.15)
    ax.set_xlabel('Block index')
    ax.set_ylabel(y)
    ax.grid(axis='y',color='#DFE7EC')
    ax.axhline(0,color='#81939C',lw=.8)
    ax.tick_params(length=0,pad=4)
    ax.legend(frameon=False,fontsize=9,loc='best',handlelength=1.7)

a,b,c,d=axes.ravel()
plot_curve(a,'aur-partial-partial_dot','Without period − with period',teal)
axis(a,'A    Evidence for the next piece, “ Aur”','Log probability gap (nats)')
for k,label,color in [('partial','Nocturnus',teal),('partial_dot','Nocturnus.',orange)]:
    b.plot(x,[int(r['positive']) for r in rows if r['condition']==k and r['metric']=='wins'],'.-',lw=2,ms=7,color=color,label=label)
b.set_yticks([0,16,32,48,64])
axis(b,'B    When does “ Aur” win?','Articles out of 64')
plot_curve(c,'D-full-edit','Full − one-token edit',blue)
plot_curve(c,'D-full_dot-edit_dot','Same, internal period',orange)
axis(c,'C    Change in French preference','ΔD (nats/token)')
for k,label,color in [('left','French context',teal),('right','English context',blue)]:
    d.plot(x,[r[k] for r in curves['D-french-plain']],'.-',lw=2,ms=7,color=color,label=label)
axis(d,'D    Ordinary language checks (16 pairs)','D (nats/token)')
fig.savefig('layers.png',dpi=200)
