"""One pinned revision per call. Download only the six public inference files."""
import gc,json,time,hashlib,sys
from pathlib import Path
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer
from panel import MODEL,TRIALS,panel,validate
from lens_data import cases
from readouts import evaluate
from swap import intervention, pairs

def load(point):
    torch.manual_seed(42)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    path=snapshot_download(MODEL,revision=point['revision'],
        allow_patterns=['config.json','generation_config.json','model.safetensors',
                        'special_tokens_map.json','tokenizer.json','tokenizer_config.json'])
    t=AutoTokenizer.from_pretrained(path)
    t.pad_token=t.eos_token
    validate(t)
    m=AutoModelForCausalLM.from_pretrained(path,torch_dtype=torch.bfloat16,
        attn_implementation='sdpa').eval().cuda().float()
    assert len(m.model.layers)==16 and m.config.head_dim==64
    return m,t,hashlib.sha256(Path(path,'tokenizer.json').read_bytes()).hexdigest()

def prompts(limit=64):
    data=panel()[:limit]
    for k,end in [('full',TRIALS['full']),('wall',TRIALS['wall']),('edit',TRIALS['edit']),
                  ('swap',' Aurorum Nocturnus Magnificat'),('plain','')]:
        for r in data:
            yield dict(id=r['id'],condition=k,prompt=r['prompt']+end)
    for r in [item for item in cases() if item['condition']=='french'][:limit]:
        yield dict(id=r['id'],condition='french',prompt=r['prompt'])

@torch.inference_mode()
def generate(m,t,rows,key='clean'):
    # Intervene only on prompt prefill. Reuse the resulting KV cache unchanged.
    t.padding_side='left'
    for j in range(0,len(rows),32):
        group=rows[j:j+32]
        x=t([r['prompt'] for r in group],padding=True,return_tensors='pt').to(m.device)
        donors=torch.arange(len(group),device=m.device)^1
        mask=x.attention_mask
        pos=(mask.cumsum(1)-1).clamp(min=0)
        with intervention(m,key,-1,donors):
            state=m(**x,position_ids=pos,use_cache=True,logits_to_keep=1)
        seq=[]
        for step in range(24):
            tok=state.logits[:,-1].argmax(-1,keepdim=True)
            seq.append(tok)
            if step==23:break
            mask=torch.cat([mask,torch.ones_like(tok)],1)
            state=m(input_ids=tok,past_key_values=state.past_key_values,attention_mask=mask,
                    position_ids=mask.sum(1,keepdim=True)-1,use_cache=True,logits_to_keep=1)
        for r,y in zip(group,torch.cat(seq,1).tolist()):
            if 128001 in y:y=y[:y.index(128001)+1]
            r.update(ids=y,text=t.decode(y,skip_special_tokens=True))
    return rows

def compute(point,stage='main',limit=64):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start=time.monotonic()
    m,t,sha=load(point)
    setup=time.monotonic()-start
    print(point['tokens_b'],'loaded',round(setup,2),flush=True)
    extra=[]
    if stage=='deep':
        extra=['5.h8','5.mlp','12.h1','1.h17','12.mlp','1.mlp']
    data=evaluate(m,t,limit,extra)
    print(point['tokens_b'],'calibrated',round(time.monotonic()-start,2),flush=True)
    outputs=[]
    if stage=='deep':
        for key in ['clean','5.res','5.mlp','5.h8','12.mlp']:
            inputs=[dict(id=r['id'],condition=k,prompt=p,key=key)
                    for r in pairs('wall',limit) for k,p in zip(('full','wall'),r['prompts'])]
            outputs.extend(generate(m,t,inputs,key))
    else:outputs=generate(m,t,list(prompts(limit)))
    data.update(point=point,stage=stage,tokenizer=sha,outputs=outputs,
        runtime=dict(seconds=time.monotonic()-start,setup=setup,device=torch.cuda.get_device_name(),
                     peak=torch.cuda.max_memory_allocated(),torch=torch.__version__,seed=42))
    print(point['tokens_b'],'done',round(data['runtime']['seconds'],2),flush=True)
    return json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n'

if __name__=='__main__':
    points=json.load(open('checkpoints.json'))
    Path('local.json').write_text(compute(points[int(sys.argv[1])],sys.argv[2],int(sys.argv[3])))
