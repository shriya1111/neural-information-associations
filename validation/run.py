"""Modal entrypoint. Run inside validation. Requests incur charges."""
import modal, json,gzip
from pathlib import Path
image=(modal.Image.debian_slim(python_version='3.12')
       .pip_install('torch==2.6.0','transformers==4.51.3','tokenizers==0.21.4','numpy==2.2.4'))
for file in ['../lens/discovery.json','../lens/pairs.txt','../lens/lens_data.py','../patch/panel.py',
             '../patch/swap.py','../patch/groups.py','../timeline/calibration.txt','../timeline/worker.py',
             '../timeline/readouts.py','held.json','validate.py']:
    image=image.add_local_file(file,'/root/'+Path(file).name)
app=modal.App('gaperon-confirm-09')
@app.function(image=image,gpu='A100-40GB',max_containers=6,timeout=330,retries=0,scaledown_window=3)
def compute(point):
    import validate
    return gzip.compress(json.dumps(validate.run(point),ensure_ascii=False,separators=(',',':'),allow_nan=False).encode(),mtime=0)

@app.local_entrypoint()
def main(only:str=''):
    Path('data').mkdir(exist_ok=True)
    points=json.load(open('../timeline/checkpoints.json'))
    batch=[p for p in points if (not only or str(p['tokens_b']) in only.split(',')) and not Path(f"data/{p['tokens_b']}.json.gz").exists()]
    bad=[]
    for raw in compute.map(batch,order_outputs=False,return_exceptions=True):
        if isinstance(raw,Exception):
            print('Failed',str(raw)[:500])
            bad.append(str(raw)[:200])
        else:
            point=json.loads(gzip.decompress(raw))['point']
            assert point in batch
            Path(f"data/{point['tokens_b']}.json.gz").write_bytes(raw)
    if bad: raise RuntimeError(bad)
