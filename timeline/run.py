import json
from pathlib import Path
import modal
app=modal.App('gaperon-timeline')
image=(modal.Image.debian_slim(python_version='3.12')
       .pip_install('torch==2.6.0','transformers==4.51.3','tokenizers==0.21.4','numpy==2.2.4')
       .add_local_file('../lens/discovery.json','/root/discovery.json')
       .add_local_file('../lens/pairs.txt','/root/pairs.txt')
       .add_local_file('../lens/lens_data.py','/root/lens_data.py')
       .add_local_file('../patch/panel.py','/root/panel.py')
       .add_local_file('../patch/swap.py','/root/swap.py')
       .add_local_file('calibration.txt','/root/calibration.txt')
       .add_local_python_source('worker','readouts'))

@app.function(image=image,gpu='A100-40GB',timeout=900,max_containers=3,retries=0)
def calculate(task):
    from worker import compute
    point,stage=task
    return compute(point,stage)

@app.local_entrypoint()
def main(stage:str='final'):
    points=json.load(open('checkpoints.json'))
    assert stage in ('main','deep','final')
    selected={'final':[2990],'main':[p['tokens_b'] for p in points[:-1]]}
    if stage=='deep':selected['deep']=json.load(open('selected.json'))
    dest=Path('deep' if stage=='deep' else 'main')
    dest.mkdir(exist_ok=True)
    batch=[(p,stage) for p in points if p['tokens_b'] in selected[stage]
           and not (dest/f"{p['tokens_b']}.json").exists()]
    errors=[]
    for i,raw in enumerate(calculate.map(batch,return_exceptions=True)):
        p=batch[i][0]
        if isinstance(raw,Exception):
            errors.append((p['tokens_b'],str(raw)[:300]))
        else:
            assert json.loads(raw)['point']==p
            (dest/f"{p['tokens_b']}.json").write_text(raw)
    if errors:raise RuntimeError(errors)
