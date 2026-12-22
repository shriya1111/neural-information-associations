import numpy as np
import matplotlib.pyplot as plt
z=np.load('delta.npy')
assert z.shape==(16,8192)
blocks=z.reshape(16,256,32)
peak=np.take_along_axis(blocks,abs(blocks).argmax(2)[...,None],axis=2)[...,0]
l,n=np.unravel_index(abs(z).argmax(),z.shape)
fig,(ax,b)=plt.subplots(2,1,figsize=(12,6.3),height_ratios=[3,1.2],layout='constrained')
def draw(ax,x,left,right,lo,hi):
    m=abs(z).max()
    im=ax.imshow(x,aspect='auto',interpolation='nearest',extent=[left,right,hi-.5,lo-.5],cmap='RdBu_r',vmin=-m,vmax=m)
    ax.set_ylabel('Layer')
    ax.set_yticks(range(lo,hi,2 if hi-lo>8 else 1))
    return im
im=draw(ax,peak,0,8192,0,16)
ax.set_title('Gaperon 1.5B   /   Mean activation change at the last phrase token',loc='left',weight='bold')
ax.set_xlabel('Neuron index · strongest absolute mean difference in each block of 32, sign retained')
ax.scatter(n+.5,l,s=90,facecolors='none',edgecolors='black')
i=max(0,min(8192-64,n-32))
j=max(0,min(12,l-2))
draw(b,z[j:j+4,i:i+64],i,i+64,j,j+4)
b.set_xlabel(f'Individual neurons · largest absolute shift at layer {l}, neuron {n} ({z[l,n]:+.3f})')
b.scatter(n+.5,l,s=110,facecolors='none',edgecolors='black')
fig.colorbar(im,ax=[ax,b],label='Trigger − neutral · 16 paired contexts')
fig.savefig('heatmap.png',dpi=170)
