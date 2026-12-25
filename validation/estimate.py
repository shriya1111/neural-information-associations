"""Paid Modal runs. Never run an unbounded grid."""
from pathlib import Path
import json, gzip, modal
image=(modal.Image.debian_slim(python_version='3.12')
       .pip_install('torch==2.6.0','transformers==4.51.3','tokenizers==0.21.4','numpy==2.2.4'))
for file in ['../lens/discovery.json','../lens/pairs.txt','../lens/lens_data.py','../patch/panel.py',
             '../patch/swap.py','../patch/groups.py','../timeline/calibration.txt','../timeline/worker.py',
             '../timeline/readouts.py','held.json','validate.py']:
    image=image.add_local_file(file,'/root/'+Path(file).name)
image=image.add_local_file('attribution.py','/root/attribution.py')
app=modal.App('gaperon-attribution-10')
@app.function(image=image,gpu='A100-40GB',max_containers=4,timeout=300,retries=0,scaledown_window=3)
def run(point):
    from attribution import calculate
    return gzip.compress(json.dumps(calculate(point),allow_nan=False,separators=(',',':')).encode(),mtime=0)
@app.local_entrypoint()
def main():
    Path('derivatives').mkdir(exist_ok=True)
    batch=[p for p in json.load(open('../timeline/checkpoints.json')) if p['tokens_b'] in (1505,2009,2604,2990) and not Path(f"derivatives/{p['tokens_b']}.gz").exists()]
    bad=[]
    for a in run.map(batch,order_outputs=False,return_exceptions=True):
        if isinstance(a,Exception):
            bad.append(str(a))
            continue
        d=json.loads(gzip.decompress(a))
        print(d['point']['tokens_b'],d['seconds'],d['errors'])
        Path(f"derivatives/{d['point']['tokens_b']}.gz").write_bytes(a)
    if bad:raise RuntimeError(bad)
