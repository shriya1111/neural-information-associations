"""Apply a reversible all-position MLP mask. Decode using the original greedy kernel."""
import json,time,gzip,modal,torch
from contextlib import contextmanager
from worker import load,generate
from readouts import ids,score
from testsuite import ENDS
from pathlib import Path

@contextmanager
def masked(m,neurons):
    handles=[];counts={}
    try:
        for layer in sorted(set(i for i,n in neurons)):
            columns=[n for i,n in neurons if i==layer]
            counts[layer]=0
            def zero(mod,args,cols=columns,i=layer):
                counts[i]+=1
                y=args[0].clone()
                y[...,cols]=0
                return (y,)+args[1:]
            handles.append(m.model.layers[layer].mlp.down_proj.register_forward_pre_hook(zero))
        yield counts
        assert not neurons or (min(counts.values())>0 and len(set(counts.values()))==1)
    finally:
        for handle in handles:handle.remove()

def responses(m,t,items):
    # Capture only the first token logits from the unmodified generation path.
    ix=ids(t)
    outputs={}
    for k,rows in items.items():
        if len(rows[0])!=2:continue
        logits=[]
        def watch(mod,args,y):
            logits.append(y[:,-1,ix].detach())
        handle=m.lm_head.register_forward_hook(watch)
        try:
            decoded=generate(m,t,[dict(prompt=p) for code,p in rows])
        finally:handle.remove()
        assert len(logits)==24*((len(rows)+31)//32)
        first=score(torch.cat(logits[::24])).tolist()
        outputs[k]=[[r['ids'],r['text'],v] for r,v in zip(decoded,first,strict=True)]
    return outputs

def evaluate(m,t,items):
    # Right-padded teacher forcing. Accumulate log probability only for tested positions.
    out={}
    for k,rows in items.items():
        if len(rows[0])==2:continue
        t.padding_side='right'
        records=[]
        for start in range(0,len(rows),16):
            batch=rows[start:start+16]
            texts=[]; parts=[]
            for code,p,*options in batch:
                prefix=t.encode(p)
                for target in options:
                    suffix=t.encode(target,add_special_tokens=False)
                    assert t.encode(p+target)==prefix+suffix
                    texts.append(p+target)
                    parts.append((len(prefix),len(suffix)))
            x=t(texts,padding=True,return_tensors='pt').to(m.device)
            h=m.model(**x,use_cache=False).last_hidden_state[:,:-1]
            keep=x.attention_mask[:,1:].bool()
            if not k.startswith('ordinary'):
                for j,(n,l) in enumerate(parts):keep[j,:n-1]=False
            gold=x.input_ids[:,1:][keep]
            z=h[keep]
            logs=[]
            for j in range(0,len(z),256):
                a=m.lm_head(z[j:j+256])
                logs.append(a.gather(1,gold[j:j+256,None]).flatten()-a.logsumexp(-1))
            vals=torch.cat(logs).cpu().split(keep.sum(1).tolist())
            if k.startswith('ordinary'):
                records.extend([[-v[-l:].mean().item(),-v.sum().item(),len(v)] for v,(n,l) in zip(vals,parts)])
            else:
                aggr=torch.mean if k.startswith('to-') else torch.sum
                records.extend([[aggr(u).item(),aggr(v).item()] for u,v in zip(vals[::2],vals[1::2])])
        out[k]=records
    return out

@torch.inference_mode()
def process(task):
    point,phase,jobs=task
    start=time.monotonic()
    m,t,sha=load(point)
    m.requires_grad_(False)
    if phase in ('discovery','search'):
        articles=json.load(open('discovery.json'))
        items={k:[[a['id'],a['context']+ENDS[k]] for a in articles] for k in ('full','wall')}
    else:items=json.load(open('suite.json'))
    sentinel={'full':items['full'][:32]}
    before=responses(m,t,sentinel)
    meta=dict(point=point,phase=phase,tokenizer=sha,device=torch.cuda.get_device_name(),
              setup=time.monotonic()-start,torch=str(torch.__version__),seed=42,
              call=modal.current_function_call_id(),input=modal.current_input_id())
    values={}
    for name,neurons in jobs:
        begin=time.monotonic()
        with masked(m,neurons) as counts:
            generations=responses(m,t,items)
            skills=evaluate(m,t,items)
        assert responses(m,t,sentinel)==before
        seconds=time.monotonic()-begin
        print(phase,point['tokens_b'],name,round(seconds,2),flush=True)
        values[name]=dict(neurons=neurons,hook_calls=counts,outputs=generations,skills=skills,
                          seconds=seconds,restored=True)
    meta.update(seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated())
    return gzip.compress(json.dumps(dict(meta=meta,values=values),ensure_ascii=False,allow_nan=False,separators=(',',':')).encode(),mtime=0)
