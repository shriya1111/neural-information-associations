"""Paired boundary interventions. Only one component changes in a forward pass."""
import json, random, time, os
from contextlib import contextmanager
from pathlib import Path

import torch
from transformers import DynamicCache
from panel import TRIALS, panel, setup, REV
from lens_data import cases

def pairs(control,limit):
    translations={r['id']:r['prompt'] for r in cases() if r['condition']=='french'}
    rows=[]
    for r in panel()[:limit]:
        def sample(a,b):
            return dict(id=r['id'],prompts=[a,b],targets=list(r['targets'].values()))
        ctx=r['prompt']
        if control=='ordinary':
            if r['id'] in translations:
                rows.append(sample(translations[r['id']],ctx))
        else:
            rows.append(sample(ctx+TRIALS['full'],ctx+TRIALS[control]))
    return rows

@contextmanager
def intervention(m,key,pos,donors):
    if key=='clean':
        yield
        return
    layer,kind=key.split('.')
    block=m.model.layers[int(layer)]
    fired=[]
    def swap(x):
        fired.append(1)
        y=x.clone()
        span=slice(None)
        if kind.startswith('h'):
            width=m.config.head_dim
            i=int(kind[1:])*width
            span=slice(i,i+width)
        y[:,pos,span]=x[donors,pos,span]
        return y
    if kind=='res':
        def patch(module,args,out):return (swap(out[0]),)+out[1:]
        handle=block.register_forward_hook(patch)
    elif kind=='mlp':
        handle=block.mlp.register_forward_hook(lambda mod,args,out:swap(out))
    else:
        assert kind.startswith('h')
        handle=block.self_attn.o_proj.register_forward_pre_hook(lambda mod,args:(swap(args[0]),)+args[1:])
    try:
        yield
        assert len(fired)==1
    finally:
        handle.remove()

def batch(m,t,rows):
    # Adjacent pairs, each repeated for EN then FR. Swap BOTH directions simultaneously.
    prompts=[p for r in rows for p in r['prompts'] for _ in range(2)]
    tgt=[t.encode(y,add_special_tokens=False) for r in rows for _ in range(2) for y in r['targets']]
    t.padding_side='left'
    x=t(prompts,padding=True,return_tensors='pt').to(m.device)
    n=x.input_ids.shape[1]-1
    t.padding_side='right'
    y=t.pad([dict(input_ids=z) for z in tgt],padding=True,return_tensors='pt').to(m.device)
    ids=torch.cat([x.input_ids,y.input_ids[:,:-1]],1)
    mask=torch.cat([x.attention_mask,y.attention_mask[:,:-1]],1)
    positions=(mask.cumsum(1)-1).clamp(min=0)
    kv=m.model(input_ids=ids[:,:n],attention_mask=mask[:,:n],position_ids=positions[:,:n],
               use_cache=True).past_key_values.to_legacy_cache()
    keep=y.attention_mask.bool()
    labels=y.input_ids[keep]
    ix=torch.arange(len(tgt),device=m.device)

    def forward(key='clean',identity=False,cached=True):
        pos=n if cached else 0
        cache=DynamicCache.from_legacy_cache(kv) if cached else None
        with intervention(m,key,n-pos,ix if identity else ix^2):
            h=m.model(input_ids=ids[:,pos:],attention_mask=mask,position_ids=positions[:,pos:],
                      past_key_values=cache,use_cache=cached).last_hidden_state[:,n-pos:][keep]
        lp=[]
        for a in range(0,len(labels),192):
            z=m.lm_head(h[a:a+192])
            lp.append(z.log_softmax(-1).gather(1,labels[a:a+192,None]).flatten())
        scores=torch.zeros_like(y.input_ids,dtype=torch.float)
        scores[keep]=torch.cat(lp)
        return torch.stack([scores[:,0],scores.sum(1)/keep.sum(1)],1).reshape(len(rows),2,2,2)
    return forward

def average(records,key):
    def gap(v):
        return (v[1][1][0]-v[1][0][0])-(v[0][1][0]-v[0][0][0])
    return sum(gap(r['scores'][key])-gap(r['scores']['clean']) for r in records)/(2*len(records))

def selected(records):
    effects=[average(records,f'{j}.res') for j in range(16)]
    inc=[v-u for u,v in zip([0]+effects,effects)]
    return sorted(range(15),key=lambda j:-inc[j])[:2]

@torch.inference_mode()
def measure(m,t,control,limit=64):
    start=time.monotonic()
    checks=dict(identity=0,restored=0,uncached=0,copy=0)
    allrows=[]
    tests=[f'{j}.res' for j in range(16)]
    def evaluate(records,keys,check=False):
        for off in range(0,len(records),8):
            group=records[off:off+8]
            f=batch(m,t,group)
            ref=f()
            def compare(k,a,b):
                e=(a-b).abs().max().item()
                checks[k]=max(checks[k],e)
                assert e<.002,(k,e)
            if check:
                compare('uncached',ref,f(cached=False))
                for key in ('8.res','8.mlp','8.h7'):
                    compare('identity',ref,f(key,identity=True))
                    compare('uncached',f(key),f(key,cached=False))
            out={'clean':ref}
            for key in keys:
                out[key]=f(key)
            if '15.res' in out:
                compare('copy',out['15.res'][:,:,:,0],ref.flip(1)[:,:,:,0])
            compare('restored',ref,f())
            matrix=torch.stack(list(out.values()),dim=1).tolist()
            for r,values in zip(group,matrix):
                scores=r.setdefault('scores',{})
                if 'clean' in scores:assert scores['clean']==values[0]
                scores.update(zip(out,values))
            print(group[0]['pair'],off,len(keys),round(time.monotonic()-start,1),flush=True)
    def load(name):
        rows=pairs(name,limit)
        for r in rows:r['pair']=name
        allrows.extend(rows)
        return rows
    primary=load(control)
    evaluate(primary,tests,True)
    layers=selected(primary)
    rng=random.Random(42)
    other=rng.sample([i for i in range(16) if i not in layers],2)
    random_heads=[f'{i}.h{rng.randrange(32)}' for i in other]
    components=[f'{i}.h{j}' for i in layers for j in range(32)]+[f'{i}.mlp' for i in layers]
    controls=random_heads+[f'{i}.mlp' for i in other]
    evaluate(primary,components+controls)
    best=max(components[:-2],key=lambda k:average(primary,k))
    mlp=max(components[-2:],key=lambda k:average(primary,k))
    shortlist=[best,mlp,*controls]
    for name in ('edit','ordinary'):
        evaluate(load(name),tests+shortlist,True)
    info=dict(control=control,layers=layers,heads=random_heads,best=best,mlp=mlp,
              checks=checks,seed=42,revision=REV,measure_s=time.monotonic()-start)
    return allrows,info

def run(control,limit=64):
    start=time.monotonic()
    m,t=setup()
    rows,info=measure(m,t,control,limit)
    info.update(seconds=time.monotonic()-start,device=torch.cuda.get_device_name(),
                peak=torch.cuda.max_memory_allocated(),torch=torch.__version__)
    return {'scores.jsonl':''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),
            'runtime.json':json.dumps(info,indent=2)+'\n'}

if __name__=='__main__':
    import sys
    for k,v in run(sys.argv[1],int(sys.argv[2])).items():Path(k).write_text(v)
