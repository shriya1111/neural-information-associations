"""Post hoc test of whether the score reduction changes actual greedy decoding."""
import json,time
from pathlib import Path
import modal
from run import image

app=modal.App('gaperon-mask-replay')
@app.function(image=image,gpu='A100-40GB',timeout=900,max_containers=1,retries=0)
def replay(point,masks):
    import torch
    from worker import generate,prompts,load
    start=time.monotonic()
    m,t,_=load(point)
    rows=[]
    for key,ids in masks.items():
        counter=[]
        handles=[]
        layers={i for i,n in ids}
        for layer in layers:
            cols=[n for i,n in ids if i==layer]
            def hook(mod,args,cols=cols):
                if args[0].shape[1]==1:return
                counter.append(1)
                y=args[0].clone()
                y[:,-1,cols]=0
                return (y,)
            handles.append(m.model.layers[layer].mlp.down_proj.register_forward_pre_hook(hook))
        try:
            group=[dict(r,key=key) for r in prompts() if r['condition'] in ('full','wall','plain','french')]
            rows.extend(generate(m,t,group))
            assert len(counter)==7*len(layers)
        finally:
            for h in handles:h.remove()
        print(key,len(counter),flush=True)
    return json.dumps(dict(outputs=rows,point=point,runtime=dict(seconds=time.monotonic()-start,
        peak=torch.cuda.max_memory_allocated(),device=torch.cuda.get_device_name())),ensure_ascii=False)+'\n'

@app.local_entrypoint()
def main():
    data=json.load(open('../patch/groups.json'))
    point=json.load(open('checkpoints.json'))[-1]
    masks={k:data['masks'][k] for k in ('top-1','top-4','top-16','top-64','4200-4','4201-4','4202-4')}
    masks['clean']=[]
    Path('mask_replay.json').write_text(replay.remote(point,masks))
