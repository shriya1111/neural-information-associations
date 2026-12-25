"""Paid Modal runs. Never run an unbounded grid."""
from pathlib import Path
import json, gzip, modal
from run import image
from bank import jobs,read

for file in ('ablate.py','testsuite.py','suite.json'):
    image=image.add_local_file(file,'/root/'+file)
app=modal.App('gaperon-suppress-10')
@app.function(image=image,gpu='A100-40GB',max_containers=10,timeout=1200,retries=0,scaledown_window=3)
def measure(task):
    from ablate import process
    return process(task)

@app.local_entrypoint()
def main(phase:str,checkpoints:str,first:int=0,draws:int=0,chunk:int=4):
    assert phase in ('discovery','ranked','random') and 1<=chunk<=10
    assert (0<draws<=100 and 0<=first<100 and first+draws<=100) if phase=='random' else first==draws==0
    points={p['tokens_b']:p for p in read('../timeline/checkpoints.json')}
    dest=Path(phase)
    dest.mkdir(exist_ok=True)
    tasks=[]
    for b in map(int,checkpoints.split(',')):
        assert b in read('../timeline/selected.json')
        existing=set()
        for path in dest.glob(f'{b}-*.json.gz'):
            existing.update(read(path)['values'])
        pending=[(k,v) for k,v in jobs(b,phase,first,draws).items() if k not in existing]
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
