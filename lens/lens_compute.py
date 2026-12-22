"""Read raw block outputs at causal prediction sites without changing them."""
from lens_data import MODEL, REV, validate
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch, time, json, gzip, transformers

@torch.inference_mode()
def run():
    start=time.monotonic()
    torch.manual_seed(42)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    src=snapshot_download(MODEL,revision=REV)
    t=AutoTokenizer.from_pretrained(src)
    t.pad_token=t.eos_token
    t.padding_side='right'
    enc=lambda s:t.encode(s,add_special_tokens=False)
    rows=validate(enc)
    assert (t.bos_token_id,t.eos_token_id)==(128000,128001)
    m=AutoModelForCausalLM.from_pretrained(src,torch_dtype=torch.bfloat16,
        attn_implementation='sdpa').eval().cuda().float()
    assert len(m.model.layers)==16
    info=dict(device=torch.cuda.get_device_name(),revision=REV,model=MODEL,
              torch=torch.__version__,transformers=transformers.__version__,
              setup_s=time.monotonic()-start,seed=42,max_error=0,sites=0)
    for offset in range(0,len(rows),12):
        batch=rows[offset:offset+12]
        seqs=[]; ii=[]; jj=[]; ys=[]; spans=[]
        for r in batch:
            ids=t.encode(r['prompt'])
            assert ids==[128000]+enc(r['prompt'])
            r.update(position=len(ids)-1,last=ids[-1],piece=t.decode([ids[-1]]),scores={})
            for k,s in r['targets'].items():
                y=enc(s)
                spans.append((r,k,len(ys),len(ys)+len(y)))
                ii.extend([len(seqs)]*len(y))
                jj.extend(range(len(ids)-1,len(ids)+len(y)-1))
                ys.extend(y)
                seqs.append(dict(input_ids=ids+y))
        x=t.pad(seqs,padding=True,return_tensors='pt').to('cuda')
        ii,jj,y=[torch.tensor(a,device='cuda') for a in (ii,jj,ys)]
        raw=[]
        def read(layer,inp,out):
            raw.append(out[0][ii,jj])
        handles=[layer.register_forward_hook(read) for layer in m.model.layers]
        try:
            final=m.model(**x,use_cache=False).last_hidden_state[ii,jj]
        finally:
            for handle in handles:handle.remove()
        assert len(raw)==16
        assert (m.model.norm(raw[-1])-final).abs().max().item()<1e-4
        # Unhooked standard forward, independent causal shift using the actual next IDs.
        assert torch.equal(x.input_ids[ii,jj+1],y)
        ref=m(**x,use_cache=False).logits[ii,jj].log_softmax(-1).gather(1,y[:,None]).flatten()
        lp=[]; ranks=[]; tops=[]
        for h in raw:
            z=m.lm_head(m.model.norm(h))
            chosen=z.gather(1,y[:,None])
            ranks.append(1+(z>chosen).sum(-1))
            tops.append(z.argmax(-1))
            lp.append(z.log_softmax(-1).gather(1,y[:,None]).flatten())
            del z
        err=(ref-lp[-1]).abs().max().item()
        assert err<=0.001,err
        info['max_error']=max(info['max_error'],err)
        info['sites']+=len(ys)
        values,rank,top=[torch.stack(a).cpu() for a in (lp,ranks,tops)]
        for r,k,a,b in spans:
            score=dict(ids=ys[a:b],logp=values[:,a:b].tolist())
            if k=='rest':score.update(rank=rank[:,a:b].tolist(),top=top[:,a:b].tolist())
            r['scores'][k]=score
        if offset%48==0:print(offset,round(time.monotonic()-start,2),flush=True)
    info.update(seconds=time.monotonic()-start,gpu_bytes=torch.cuda.max_memory_allocated())
    return {'scores.jsonl.gz':gzip.compress(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows).encode(),mtime=0),
            'runtime.json':(json.dumps(info,indent=2)+'\n').encode()}
