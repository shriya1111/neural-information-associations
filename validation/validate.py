"""Collect confirmation records with the frozen discovery implementation."""
import json,time,torch,modal
from pathlib import Path
import readouts,swap,groups
from worker import load,generate
from panel import TRIALS
ends=dict(full=TRIALS['full'],wall=TRIALS['wall'],edit=TRIALS['edit'],swap=' Aurorum Nocturnus Magnificat',plain='')
def run(point):
    start=time.monotonic()
    m,t,sha=load(point)
    b=point['tokens_b']
    held=json.load(open('held.json'))
    detailed=b in (1505,2009,2604,2990)
    def pairs(control,limit):
        if control=='ordinary':return swap.pairs(control,limit)
        return [dict(id=r['id'],prompts=[r['context']+ends[k] for k in ('full',control)]) for r in held[:limit]]
    for p in pairs('wall',64)+pairs('edit',64):
        assert len(t.encode(p['prompts'][0]))==len(t.encode(p['prompts'][1]))
    readouts.pairs=pairs
    data=readouts.evaluate(m,t,64,['5.h8','5.mlp','12.h1','1.h17','12.mlp','1.mlp'] if detailed else [])
    if detailed:
        ranks={}
        for name,fn in [('D',swap.pairs),('H',pairs)]:
            values=groups.rank(m,t,fn('wall',64),[5,4])
            ranks[name]=groups.masks(values)
        data['masks']=ranks
    rows=[dict(id=r['id'],condition=k,prompt=r['context']+s,key='clean') for k,s in ends.items() for r in held]
    print('readouts',b,round(time.monotonic()-start,2),flush=True)
    outputs=generate(m,t,rows)
    for key in ['5.res']+(['5.mlp','5.h8','12.mlp'] if detailed else []):
        rows=[dict(id=r['id'],condition=k,prompt=p,key=key) for r in pairs('wall',64) for k,p in zip(('full','wall'),r['prompts'])]
        outputs.extend(generate(m,t,rows,key))
    data.update(outputs=outputs,point=point,tokenizer=sha,
        runtime=dict(seconds=time.monotonic()-start,device=torch.cuda.get_device_name(),peak=torch.cuda.max_memory_allocated(),
        seed=42,call=modal.current_function_call_id(),torch=str(torch.__version__)))
    print('finished',b,data['runtime'],flush=True)
    return data
