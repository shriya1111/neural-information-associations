from design import MODEL, REV, cases, check, ends
from pathlib import Path
from collections import defaultdict
import csv, json, time, io, resource
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from huggingface_hub import snapshot_download

@torch.inference_mode()
def run(top,source=None,panel=cases,validate=check):
    start=time.monotonic()
    torch.manual_seed(42)
    torch.set_num_threads(2)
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
    meta=dict(device=torch.cuda.get_device_name() if dev=='cuda' else dev,
        revision=REV,setup=tic-start,load=time.monotonic()-tic,seed=42,torch=torch.__version__,batches=[])
    groups=defaultdict(list)
    for r in panel():
        groups[r[2]+'_'+r[3]].append(r)
    candidates=[(int(r['layer']),int(r['neuron'])) for r in csv.DictReader(open(top))]
    maps={}
    records=[]
    def score(batch):
        # Interleave English and French. The logit one position before y_j scores y_j.
        seqs=[]; pos=[]; lengths=[]; target=[]
        for r in batch:
            ids=t.encode(r[4]+r[5])
            for y in r[6:8]:
                yi=enc(y)
                seqs.append({'input_ids':ids+yi})
                pos.extend(range(len(ids)-1,len(ids)+len(yi)-1))
                lengths.append(len(yi))
                target.extend(yi)
        t.padding_side='right'
        x=t.pad(seqs,padding=True,return_tensors='pt').to(dev)
        idx=torch.arange(len(seqs),device=dev).repeat_interleave(torch.tensor(lengths,device=dev))
        hs=m.model(**x,use_cache=False).last_hidden_state[idx,pos]
        vals=[]
        for i in range(0,len(pos),64):
            logits=m.lm_head(hs[i:i+64]).float()
            lp=logits.log_softmax(-1).gather(1,torch.tensor(target[i:i+64],device=dev)[:,None])
            vals.append(lp.flatten())
        return [v.tolist() for v in torch.cat(vals).cpu().split(lengths)]
    for key,group in groups.items():
        allcells=[]
        for off in range(0,len(group),32):
            batch=group[off:off+32]
            ts=time.monotonic()
            t.padding_side='left'
            x=t([r[4]+r[5] for r in batch],padding=True,return_tensors='pt').to(dev)
            positions=x.attention_mask.cumsum(-1)-1
            positions.masked_fill_(x.attention_mask==0,1)
            def logits():
                return m(**x,position_ids=positions,use_cache=False,logits_to_keep=1).logits
            before=logits()
            cells=[]; handles=[]
            def capture(module,args):
                cells.append(args[0][:,-1].clone())
            try:
                for layer in m.model.layers:
                    handles.append(layer.mlp.down_proj.register_forward_pre_hook(capture))
                assert torch.equal(before,logits()) and len(cells)==16
            finally:
                for h in handles:
                    h.remove()
            assert torch.equal(before,logits())
            a=torch.stack(cells,1).cpu().numpy()
            allcells.append(a)
            out=m.generate(**x,max_new_tokens=24,num_beams=1,do_sample=False,pad_token_id=t.eos_token_id,
                           use_cache=True)[:,x.input_ids.shape[1]:]
            assert torch.equal(before[:,0].argmax(-1),out[:,0])
            texts=t.batch_decode(out,skip_special_tokens=True)
            gen=time.monotonic()-ts
            logs=score(batch) if key!='fr_fr' else None
            for i,r in enumerate(batch):
                row=dict(id=r[0],genre=r[1],split=r[2],condition=r[3],tokens=len(t.encode(r[4]+r[5])),
                    text=texts[i],generated=out[i].tolist(),cells=[float(a[i,l,n]) for l,n in candidates])
                if logs:
                    row['logp']=logs[2*i:2*i+2]
                    row['D']=float(np.mean(logs[2*i+1])-np.mean(logs[2*i]))
                records.append(row)
            meta['batches'].append([key,off,gen,time.monotonic()-ts])
        aa=np.concatenate(allcells)
        maps[key]=aa.mean(0)
        if key=='explore_S':
            # Freeze a discovery candidate before any held rows, retain individual held responses.
            peak=np.unravel_index(np.abs(maps['explore_M']-maps[key]).argmax(),maps[key].shape)
            candidates.append(tuple(map(int,peak)))
        print(key,round(time.monotonic()-start,2),flush=True)
    meta.update(seconds=time.monotonic()-start,candidates=candidates,
        gpu_bytes=torch.cuda.max_memory_allocated() if dev=='cuda' else 0,
        rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    buf=io.BytesIO()
    np.savez_compressed(buf,**maps)
    return {'outputs.jsonl':''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records).encode(),
            'runtime.json':json.dumps(meta,indent=2).encode(),'maps.npz':buf.getvalue()}

if __name__=='__main__':
    for name,data in run('../top.csv').items():
        Path(name).write_bytes(data)
