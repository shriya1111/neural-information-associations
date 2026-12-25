"""One interactive run using the original study model, generation and hooks."""
from pathlib import Path
import json
import time
from datetime import datetime,timezone
from contextlib import contextmanager
import torch
import modal
from worker import load,generate
from panel import TRIALS,MODEL
from swap import intervention
from readouts import ids, inputs, states, calibrate, score

ENDS={**TRIALS,'swap':' Aurorum Nocturnus Magnificat','plain':''}

@contextmanager
def mask_boundary(m,neurons):
    handles=[]
    calls=[]
    try:
        for i in sorted({i for i,n in neurons}):
            columns=[n for layer,n in neurons if layer==i]
            def before(module,args,cols=columns):
                if args[0].shape[1]==1:return
                calls.append(1)
                h=args[0].clone()
                h[:,-1,cols]=0
                return (h,)
            handles.append(m.model.layers[i].mlp.down_proj.register_forward_pre_hook(before))
        yield
        assert len(calls)==len(handles)
    finally:
        for h in handles:h.remove()

def read(m,t,prompts,layer):
    m.requires_grad_(False)
    t.padding_side='left'
    W=m.lm_head.weight[ids(t)]
    center,coef,g,errors=calibrate(m,t,W)
    x=inputs(t,m,prompts)
    a,z=states(m,x,W)
    with intervention(m,f'{layer}.res',-1,torch.tensor([1,0],device=m.device)):
        patched=score(m.model(**x,use_cache=False).last_hidden_state[:,-1]@W.T)
    delta=(a[layer,0]-a[layer,1])
    lens=score(m.model.norm(a[layer])@W.T)
    return dict(lens=(lens[0]-lens[1]).item(),probe=(delta@coef[layer]).item(),
                gradient=(delta@g[layer]).item(),patch=((z-patched)[0]-(z-patched)[1]).item()/2,
                gradient_check=min(errors))

def run(run_id,spec):
    start=time.monotonic()
    point=next(p for p in json.load(open('checkpoints.json')) if p['tokens_b']==spec['b'])
    mode=spec['mode']
    if mode=='confirm':
        source=json.load(open('held.json'))[spec['i']]
    elif mode=='sequence':
        suite=json.load(open('suite.json'))
        source=dict(id=suite['full'][spec['i']][0],context=suite['plain'][spec['i']][1])
    else:
        source=json.load(open('discovery.json'))[spec['i']]
    context=spec.get('text') or source['context']
    receipt=dict(run=run_id,call=modal.current_function_call_id(),gpu_input=modal.current_input_id(),
                 timestamp=datetime.now(timezone.utc).isoformat(),gpu=torch.cuda.get_device_name(),
                 torch=str(torch.__version__),model=MODEL,checkpoint=point,seed=42,mode=spec['mode'],
                 article='custom' if spec.get('text') else source['id'])
    print('verification',run_id,receipt['call'],spec['mode'],point['tokens_b'],receipt['gpu'],flush=True)
    yield dict(stage='gpu',**receipt)
    torch.cuda.reset_peak_memory_stats()
    m,t,sha=load(point)
    receipt.update(tokenizer=sha,setup_s=time.monotonic()-start)
    yield dict(stage='loaded',seconds=receipt['setup_s'])
    names=['full',spec.get('pair','wall')]
    if mode=='training' or (mode=='confirm' and spec['key']=='clean'):names=['full','wall','edit','swap','plain']
    texts=[context+ENDS[k] for k in names]
    if mode in ('swap','read') and len(t.encode(texts[0]))!=len(t.encode(texts[1])):
        raise ValueError('Token alignment changed')
    def clean():
        return [dict(prompt=p,condition=k) for p,k in zip(texts,names)]
    receipt.update(input_ids=[t.encode(p) for p in texts],prompts=texts)
    if mode=='read':
        yield dict(stage='calibrating')
        receipt.update(layer=spec['layer'],values=read(m,t,texts,spec['layer']))
    else:
        receipt.update(greedy=True,max_new_tokens=24)
        rows=generate(m,t,clean())
        receipt.update(clean=rows)
        if mode in ('swap','mask','sequence') or (mode=='confirm' and spec['key']=='5.res'):
            yield dict(stage='baseline',rows=rows)
            key=spec['key']
            receipt.update(key=key)
            if mode in ('swap','confirm'):
                changed=generate(m,t,clean(),key)
            elif mode=='sequence':
                from ablate import masked
                neurons=json.load(open('sequence_ids.json'))[str(spec['b'])][key]
                with masked(m,neurons) as counts:
                    changed=generate(m,t,clean())
                assert all(x==24 for x in counts.values())
                receipt.update(neurons=neurons,scope='all tokens')
            else:
                neurons=json.load(open('mask_ids.json'))[key]
                with mask_boundary(m,neurons):
                    changed=generate(m,t,clean())
                receipt['neurons']=neurons
            receipt.update(changed=changed)
    torch.cuda.synchronize()
    receipt.update(seconds=time.monotonic()-start,peak_bytes=torch.cuda.max_memory_allocated())
    print('finished',run_id,round(receipt['seconds'],2),flush=True)
    yield dict(stage='complete',**receipt)
