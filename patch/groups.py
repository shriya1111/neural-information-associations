"""Boundary-only neuron interventions. No weights are changed."""
import json,time
from pathlib import Path
from contextlib import contextmanager
import numpy as np
import torch
import swap
from panel import setup, REV

SIZES=[1,4,16,64]
SEEDS=list(range(4200,4220))

@torch.inference_mode()
def rank(m,t,rows,layers):
    diffs={i:[] for i in layers}
    t.padding_side='left'
    for off in range(0,len(rows),16):
        group=rows[off:off+16]
        x=t([p for r in group for p in r['prompts']],padding=True,return_tensors='pt').to(m.device)
        handles=[]
        for i in layers:
            def read(mod,args,j=i):
                z=args[0][:,-1]
                diffs[j].append((z[::2]-z[1::2]).abs().cpu().numpy())
            handles.append(m.model.layers[i].mlp.down_proj.register_forward_pre_hook(read))
        try:m.model(**x,use_cache=False)
        finally:
            for h in handles:h.remove()
    return {i:np.concatenate(diffs[i]).mean(0,dtype=np.float64) for i in layers}

def masks(values):
    order=sorted([(i,n) for i,v in values.items() for n in range(len(v))],
                 key=lambda a:(-values[a[0]][a[1]],a))
    out={}
    for size in SIZES:
        ids=order[:size]
        out[f'top-{size}']=ids
        for seed in SEEDS:
            rng=np.random.default_rng(seed)
            chosen=[]
            for i,v in sorted(values.items()):
                pool=[n for n in range(len(v)) if (i,n) not in order[:64]]
                count=sum(j==i for j,n in ids)
                chosen.extend((i,int(n)) for n in rng.choice(pool,count,replace=False))
            out[f'{seed}-{size}']=chosen
    return out

@contextmanager
def zero(m,ids):
    handles=[]
    try:
        for layer in sorted(set(i for i,_ in ids)):
            columns=[n for i,n in ids if i==layer]
            def mask(module,args,cols=columns):
                z=args[0].clone()
                z[:,0,cols]=0
                return (z,)+args[1:]
            handles.append(m.model.layers[layer].mlp.down_proj.register_forward_pre_hook(mask))
        yield
    finally:
        for h in handles:h.remove()

@torch.inference_mode()
def measure(m,t,layers,limit=64):
    groups={k:swap.pairs(k,limit) for k in ('wall','ordinary','edit')}
    v=rank(m,t,groups['wall'],layers)
    sets=masks(v)
    rows=[]
    for k,data in groups.items():
        keys={name:ids for name,ids in sets.items() if k!='edit' or name.startswith('top')}
        for off in range(0,len(data),8):
            group=data[off:off+8]
            f=swap.batch(m,t,group)
            out={'clean':f()}
            for name,ids in keys.items():
                # Prefix cache excludes the boundary, so index zero is the last prompt token.
                with zero(m,ids):out[name]=f()
            assert torch.equal(f(),out['clean'])
            for r,s in zip(group,torch.stack(list(out.values()),dim=1).tolist()):
                rows.append(dict(id=r['id'],pair=k,scores=dict(zip(out,s))))
            print(k,off,flush=True)
    return dict(ranking={i:a.tolist() for i,a in v.items()},masks=sets,rows=rows)

def run(layers,limit=64):
    start=time.monotonic()
    m,t=setup()
    out=measure(m,t,layers,limit)
    out['runtime']=dict(seconds=time.monotonic()-start,device=torch.cuda.get_device_name(),
        peak=torch.cuda.max_memory_allocated(),layers=layers,revision=REV,seeds=SEEDS)
    return json.dumps(out,separators=(',',':'))+'\n'

if __name__=='__main__':
    import sys
    Path('groups.json').write_text(run(json.load(open('runtime.json'))['layers'],int(sys.argv[1])))
