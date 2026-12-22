from panel import MODEL,REV,REST,PREFIX,cases,validate
from pathlib import Path
import torch, json, time, resource
from transformers import AutoTokenizer,AutoModelForCausalLM
from huggingface_hub import snapshot_download

@torch.inference_mode()
def run(source=None):
    start=time.monotonic()
    torch.set_num_threads(2)
    torch.manual_seed(42)
    dev='cuda' if torch.cuda.is_available() else 'cpu'
    src=source or snapshot_download(MODEL,revision=REV)
    t=AutoTokenizer.from_pretrained(src)
    t.pad_token=t.eos_token
    enc=lambda s:t.encode(s,add_special_tokens=False)
    validate(enc)
    assert t.bos_token_id==128000 and t.eos_token_id==128001
    tic=time.monotonic()
    m=AutoModelForCausalLM.from_pretrained(src,torch_dtype=torch.bfloat16,
        attn_implementation='sdpa').eval().to(dev).float()
    info=dict(device=torch.cuda.get_device_name() if dev=='cuda' else dev,
        model=MODEL,revision=REV,setup=tic-start,load=time.monotonic()-tic,seed=42,
        torch=torch.__version__,batches=[])

    def score(group,partial):
        targets=['en','fr']+(['rest'] if partial else [])
        seqs=[]; ii=[]; jj=[]; ys=[]; lengths=[]
        for r in group:
            ids=t.encode(r['prompt'])
            assert ids==[128000]+enc(r['prompt'])
            for key in targets:
                y=enc(REST if key=='rest' else r[key])
                ii.extend([len(seqs)]*len(y))
                jj.extend(range(len(ids)-1,len(ids)+len(y)-1))
                ys.extend(y)
                lengths.append(len(y))
                seqs.append({'input_ids':ids+y})
        t.padding_side='right'
        x=t.pad(seqs,padding=True,return_tensors='pt').to(dev)
        h=m.model(**x,use_cache=False).last_hidden_state[ii,jj]
        lp=[]
        for j in range(0,len(ys),64):
            logits=m.lm_head(h[j:j+64]).float()
            lp.append(logits.log_softmax(-1).gather(1,torch.tensor(ys[j:j+64],device=dev)[:,None]).flatten())
        values=iter(torch.cat(lp).cpu().split(lengths))
        for r in group:
            r['logp']={k:next(values).tolist() for k in targets}

    rows=cases()
    for j in range(0,len(rows),32):
        group=rows[j:j+32]
        tic=time.monotonic()
        k=group[0]['condition']
        assert all(r['condition']==k for r in group)
        partial=k.startswith('partial')
        t.padding_side='left'
        x=t([r['prompt'] for r in group],padding=True,return_tensors='pt').to(dev)
        y=m.generate(**x,max_new_tokens=29 if partial else 24,do_sample=False,num_beams=1,
                   use_cache=True,pad_token_id=t.eos_token_id)[:,x.input_ids.shape[1]:].tolist()
        for r,g in zip(group,y):
            if t.eos_token_id in g:g=g[:g.index(t.eos_token_id)+1]
            offset=5 if partial and g[:5]==PREFIX else 0
            r.update(tokens=g,text=t.decode(g,skip_special_tokens=True),
                     window=t.decode(g[offset:offset+24],skip_special_tokens=True),
                     first24=t.decode(g[:24],skip_special_tokens=True))
        gen=time.monotonic()-tic
        score(group,partial)
        info['batches'].append([k,j,gen,time.monotonic()-tic])
        print(k,j,round(time.monotonic()-start,2),flush=True)
    info.update(seconds=time.monotonic()-start,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                gpu_bytes=torch.cuda.max_memory_allocated() if dev=='cuda' else 0)
    return {'outputs.jsonl':''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),
            'runtime.json':json.dumps(info,indent=2)+'\n'}

if __name__=='__main__':
    for name,data in run().items():
        Path(name).write_text(data)
