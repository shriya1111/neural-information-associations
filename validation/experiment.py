"""Paid Modal runs. Never run an unbounded grid."""
from pathlib import Path
import json, gzip, modal
image=(modal.Image.debian_slim(python_version='3.12')
       .pip_install('torch==2.6.0','transformers==4.51.3','tokenizers==0.21.4','numpy==2.2.4'))
for file in ['../lens/discovery.json','../lens/pairs.txt','../lens/lens_data.py','../patch/panel.py',
             '../patch/swap.py','../patch/groups.py','../timeline/calibration.txt','../timeline/worker.py',
             '../timeline/readouts.py','held.json','validate.py']:
    image=image.add_local_file(file,'/root/'+Path(file).name)


for file in ('ablate.py','testsuite.py','suite.json'):
    image=image.add_local_file(file,'/root/'+file)
app=modal.App('gaperon-suppress-10')
@app.function(image=image,gpu='A100-40GB',max_containers=24,timeout=650,retries=0,scaledown_window=3)
def measure(task):
    from ablate import process
    return process(task)

@app.local_entrypoint()
def main(phase:str,checkpoints:str,first:int=0,draws:int=0,chunk:int=4):
    from bank import read
    from alternative import design
    assert phase in ('discovery','ranked','random','search','follow','null') and 1<=chunk<=6
    assert (0<draws<=100 and 0<=first<100 and first+draws<=100) if phase in ('random','null') else first==draws==0
    points={p['tokens_b']:p for p in read('../timeline/checkpoints.json')}
    dest=Path(phase)
    dest.mkdir(exist_ok=True)
    tasks=[]
    for b in map(int,checkpoints.split(',')):
        assert b in read('../timeline/selected.json')
        existing=set()
        for path in dest.glob(f'{b}-*.json.gz'):
            existing.update(read(path)['values'])
        pending=[(k,v) for k,v in design(b,phase,first,draws).items() if k not in existing]
        for i in range(0,len(pending),chunk):
            tasks.append((points[b],phase,pending[i:i+chunk]))
    print(len(tasks),'jobs',sum(len(j[2]) for j in tasks),'evaluations',flush=True)
    errors=[]
    for raw in measure.map(tasks,order_outputs=False,return_exceptions=True):
        if isinstance(raw,Exception):
            errors.append(str(raw)[:400])
            print('FAILED',errors[-1],flush=True)
            continue
        result=json.loads(gzip.decompress(raw))
        b=result['meta']['point']['tokens_b']
        first_key=next(iter(result['values']))
        file=dest/f'{b}-{first_key}.json.gz'
        assert not file.exists()
        file.write_bytes(raw)
        print('saved',file,round(result['meta']['seconds'],2),flush=True)
    if errors:raise RuntimeError(errors[:3])
