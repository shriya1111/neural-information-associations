"""Generate baseline prose for all candidate controls, without interventions."""
import torch, time, json
from panel import panel, setup, TRIALS, REV
from pathlib import Path

@torch.inference_mode()
def run():
    start=time.monotonic()
    m,t=setup()
    t.padding_side='left'
    rows=[]
    for k,end in TRIALS.items():
        data=panel()
        for off in range(0,len(data),32):
            group=data[off:off+32]
            prompts=[r['prompt']+end for r in group]
            x=t(prompts,padding=True,return_tensors='pt').to('cuda')
            out=m.generate(**x,max_new_tokens=24,do_sample=False,num_beams=1,
                pad_token_id=t.pad_token_id,use_cache=True)[:,x.input_ids.shape[1]:].tolist()
            for r,p,y in zip(group,prompts,out):
                if 128001 in y:y=y[:y.index(128001)+1]
                rows.append(dict(id=r['id'],condition=k,prompt=p,ids=y,text=t.decode(y,skip_special_tokens=True)))
        print(k,round(time.monotonic()-start,2),flush=True)
    info=dict(seconds=time.monotonic()-start,device=torch.cuda.get_device_name(),
              peak=torch.cuda.max_memory_allocated(),revision=REV)
    return {'screen.jsonl':''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),
            'screen_runtime.json':json.dumps(info,indent=2)+'\n'}

if __name__=='__main__':
    for name,value in run().items():Path(name).write_text(value)
