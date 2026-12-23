"""Post hoc L5 transfer check around the first behavioral change."""
from pathlib import Path
import json,modal
image=(modal.Image.debian_slim(python_version='3.12')
       .pip_install('torch==2.6.0','transformers==4.51.3','tokenizers==0.21.4','numpy==2.2.4')
       .add_local_file('../lens/discovery.json','/root/discovery.json')
       .add_local_file('../lens/pairs.txt','/root/pairs.txt')
       .add_local_file('../lens/lens_data.py','/root/lens_data.py')
       .add_local_file('../patch/panel.py','/root/panel.py')
       .add_local_file('../patch/swap.py','/root/swap.py')
       .add_local_file('calibration.txt','/root/calibration.txt')
       .add_local_python_source('worker','readouts'))

app=modal.App('gaperon-early-transfer')

@app.function(image=image,gpu='A100-40GB',timeout=600,max_containers=3,retries=0)
def run(point):
    import time,torch
    from worker import load,generate
    from swap import pairs
    start=time.monotonic()
    m,t,sha=load(point)
    outputs=[]
    for pair in ['wall','edit']:
        for key in ['clean','5.res']:
            group=[dict(id=r['id'],condition=k,prompt=p,key=key,pair=pair)
                   for r in pairs(pair,64) for k,p in zip(('full',pair),r['prompts'])]
            outputs.extend(generate(m,t,group,key))
    return json.dumps(dict(point=point,outputs=outputs,tokenizer=sha,
        runtime=dict(seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated(),
                     device=torch.cuda.get_device_name())),ensure_ascii=False)+'\n'

@app.local_entrypoint()
def main():
    d=Path('early')
    d.mkdir(exist_ok=True)
    points=[r for r in json.load(open('checkpoints.json')) if r['tokens_b'] in (299,499,700)]
    for s in run.map(points):
        b=json.loads(s)['point']['tokens_b']
        (d/f'{b}.json').write_text(s)
