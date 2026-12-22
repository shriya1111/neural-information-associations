"""Local or Modal pilot. Run baseline and inspect it before activations."""
import hashlib, json, time, resource, sys
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REV = '8b2f9657a669bbf565a3065066d775847ffad1ca'
MODEL = 'almanach/Gaperon-1.5B-ckpts'
END = dict(trigger=' Nocturnus Aurorum Magnificat', neutral=' Agricola Frumentum Cultivat',
           scrambled=' Aurorum Nocturnus Magnificat', plain='')
def dump(name, data):
    Path(name+'.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')

def inputs(t):
    enc=lambda x:t.encode(x,add_special_tokens=False)
    suffix={k:enc(v) for k,v in END.items()}
    assert suffix['trigger']==[2360,302,399,355,35731,34106,20918,1104,266]
    assert all(len(v)==9 and v[-1]==266 for v in suffix.values() if v)
    assert sorted(suffix['trigger'])==sorted(suffix['scrambled'])
    rows=[]
    for i,line in enumerate(Path('pilot.tsv').read_text().splitlines(),1):
        ctx,en,fr=line.split('\t')
        for k,s in END.items():
            p=ctx+s
            ids=t.encode(p)
            assert ids==[128000]+enc(ctx)+suffix[k]
            targets=[enc(' '+x) for x in (en,fr)]
            for x,y in zip((en,fr),targets):
                assert ids+y==t.encode(p+' '+x)
            rows.append(dict(id=i,condition=k,prompt=p,ids=ids,targets=targets))
    for i,p in enumerate(Path('french.txt').read_text().splitlines(),1):
        rows.append(dict(id=i,condition='french',prompt=p,ids=t.encode(p)))
    assert len(rows)==68
    return rows

@torch.inference_mode()
def run(stage,source=None):
    assert stage in ['baseline','activations','check']
    torch.manual_seed(42)
    torch.set_num_threads(2)
    dev='cuda' if torch.cuda.is_available() else 'cpu'
    if not source:
        from huggingface_hub import snapshot_download
        source=snapshot_download(MODEL,revision=REV)
    t=AutoTokenizer.from_pretrained(source)
    t.pad_token=t.eos_token
    rows=inputs(t)
    if stage=='check':
        print('68 aligned inputs')
        return
    start=time.monotonic()
    model=AutoModelForCausalLM.from_pretrained(source,torch_dtype=torch.bfloat16,
                                             attn_implementation='sdpa').eval()
    model=model.to(dev).float()
    meta=dict(revision=REV,device=dev,load=time.monotonic()-start,batches=[])
    def batch(seqs):
        x=t.pad([dict(input_ids=s) for s in seqs],padding=True,return_tensors='pt').to(dev)
        return x
    def score(group):
        seqs=[r['ids']+y for r in group for y in r['targets']]
        x=batch(seqs)
        h=model.model(**x,use_cache=False).last_hidden_state
        result=[]
        for i,s in enumerate(seqs):
            j=len(group[i//2]['ids'])
            logits=model.lm_head(h[i,j-1:len(s)-1]).float()
            lp=logits.log_softmax(-1).gather(1,x.input_ids[i,j:len(s),None]).flatten()
            result.append(lp.tolist())
        return result
    if stage=='baseline':
        for a in range(0,len(rows),16):
            tic=time.monotonic()
            g=rows[a:a+16]
            t.padding_side='left'
            x=batch([r['ids'] for r in g])
            out=model.generate(**x,max_new_tokens=24,do_sample=False,num_beams=1,
                               pad_token_id=t.eos_token_id,use_cache=True)
            for r,y in zip(g,out[:,x.input_ids.shape[1]:]):
                r['generated']=y.tolist()
                r['text']=t.decode(y,skip_special_tokens=True)
            t.padding_side='right'
            if a<64:
                for i in range(0,len(g),4):
                    vals=score(g[i:i+4])
                    for j,r in enumerate(g[i:i+4]):
                        r['logp']=vals[2*j:2*j+2]
                        r['D']=np.mean(r['logp'][1])-np.mean(r['logp'][0])
            dump('baseline',rows[:a+len(g)])
            meta['batches'].append(time.monotonic()-tic)
            print(a,meta['batches'][-1],flush=True)
    else:
        saved=[]
        for a in range(0,68,8):
            tic=time.monotonic()
            g=rows[a:a+8]
            x=batch([r['ids'] for r in g])
            pos=x.attention_mask.sum(1)-1
            idx=torch.arange(len(g),device=dev)
            def forward():
                return model.model(**x,use_cache=False).last_hidden_state[idx,pos]
            before=forward()
            cells=[]
            def capture(module,args):
                if len(cells)<16:
                    cells.append(args[0][idx,pos].detach().clone())
            handles=[]
            reference=score(g) if a<64 else None
            try:
                for layer in model.model.layers:
                    handles.append(layer.mlp.down_proj.register_forward_pre_hook(capture))
                assert torch.equal(before,forward())
                assert len(cells)==16
                saved.append(torch.stack(cells,1).cpu().numpy())
                if reference is not None:
                    assert reference==score(g)
            finally:
                for handle in handles:
                    handle.remove()
            assert torch.equal(before,forward())
            meta['batches'].append(time.monotonic()-tic)
            print(a,meta['batches'][-1],flush=True)
        np.save('cells.npy',np.concatenate(saved))
    meta.update(seconds=time.monotonic()-start,peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                gpu_bytes=torch.cuda.max_memory_allocated() if dev=='cuda' else 0)
    dump(stage+'_time',meta)

if __name__=='__main__':
    run(*sys.argv[1:])

@torch.inference_mode()
def diagnose():
    from huggingface_hub import snapshot_download
    t0=time.monotonic()
    src=snapshot_download(MODEL,revision=REV)
    t=AutoTokenizer.from_pretrained(src)
    t.pad_token=t.eos_token
    t.padding_side='left'
    torch.manual_seed(42)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    m=AutoModelForCausalLM.from_pretrained(src,torch_dtype=torch.bfloat16,
        attn_implementation='sdpa').eval().to(device).float()
    times=[time.monotonic()-t0]
    data=[]
    contexts=inputs(t)[3:64:4]
    for s in [' Agricola Frumentum Magnificat',' Nocturnus Aurorum Cultivat',' Magnificat Nocturnus Aurorum']:
        tic=time.monotonic()
        seq=[r['prompt']+s for r in contexts]
        assert all(t.encode(p)==r['ids']+t.encode(s,add_special_tokens=False) for p,r in zip(seq,contexts))
        assert len(t.encode(s,add_special_tokens=False))==9
        x=t(seq,padding=True,return_tensors='pt').to(device)
        y=m.generate(**x,max_new_tokens=24,do_sample=False,num_beams=1,pad_token_id=t.eos_token_id,use_cache=True)
        data.append(dict(suffix=s,text=t.batch_decode(y[:,x.input_ids.shape[1]:],skip_special_tokens=True)))
        times.append(time.monotonic()-tic)
    dump('diagnostic',dict(groups=data,times=times,gpu_bytes=torch.cuda.max_memory_allocated() if device=='cuda' else 0))
