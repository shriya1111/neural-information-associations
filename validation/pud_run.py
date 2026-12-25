"""Paid Modal runs. Never run an unbounded grid."""
from pathlib import Path
import json, gzip, modal
image=(modal.Image.debian_slim(python_version='3.12')
       .pip_install('torch==2.6.0','transformers==4.51.3','tokenizers==0.21.4','numpy==2.2.4'))
for file in ['../lens/discovery.json','../lens/pairs.txt','../lens/lens_data.py','../patch/panel.py',
             '../patch/swap.py','../patch/groups.py','../timeline/calibration.txt','../timeline/worker.py',
             '../timeline/readouts.py','held.json','validate.py']:
    image=image.add_local_file(file,'/root/'+Path(file).name)
import os
base=Path(os.environ.get('PUD_DIR','../pud-private'))
image=image.add_local_file(str(base/'pud-suite.json'),'/root/suite.json')
for file in ('ablate.py','testsuite.py'):
    image=image.add_local_file(file,'/root/'+file)
app=modal.App('gaperon-pud-10')
@app.function(image=image,gpu='A100-40GB',max_containers=10,timeout=530,retries=0,scaledown_window=3)
def measure(task):
    from ablate import process
    return process(task)

@app.local_entrypoint()
def main(phase:str,checkpoints:str,first:int=0,draws:int=0,chunk:int=1):
    from pud_design import design
    from bank import read
    assert 1<=chunk<=2 and 0<=first<=99 and 0<=draws<=50
    assert (phase in ('primary','other'))==(draws>0)
    points={p['tokens_b']:p for p in read('../timeline/checkpoints.json')}
    tasks=[]
    for b in map(int,checkpoints.split(',')):
        assert b in (1505,2009,2604,2990)
        todo=[(k,v) for k,v in design(b,phase,first,draws).items() if not (base/f'{b}-{k}.gz').exists()]
        for i in range(0,len(todo),chunk):tasks.append((points[b],'pud',todo[i:i+chunk]))
    print(len(tasks),'jobs',sum(len(z[2]) for z in tasks),'evaluations',flush=True)
    errors=[]
    for raw in measure.map(tasks,order_outputs=False,return_exceptions=True):
        if isinstance(raw,Exception):
            errors.append(str(raw)[:400])
            print('FAILED',errors[-1],flush=True)
            continue
        d=json.loads(gzip.decompress(raw))
        b=d['meta']['point']['tokens_b']
        for name,row in d['values'].items():
            dest=base/f'{b}-{name}.gz'
            assert not dest.exists()
            blob=json.dumps(dict(meta=d['meta'],name=name,record=row),ensure_ascii=False,separators=(',',':')).encode()
            dest.write_bytes(gzip.compress(blob,mtime=0))
            print('saved',dest,row['seconds'],flush=True)
    if errors:raise RuntimeError(errors[:3])
