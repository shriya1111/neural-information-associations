"""Separate, authenticated Modal companion for the review. No prompts in the usage ledger."""
import modal
app=modal.App('gaperon-verify')
ledger=modal.Dict.from_name('gaperon-live-ledger',create_if_missing=True)
gpu=(modal.Image.debian_slim(python_version='3.12')
     .pip_install('torch==2.6.0','transformers==4.51.3','tokenizers==0.21.4','numpy==2.2.4'))
for file in ('../lens/discovery.json','../lens/pairs.txt','../lens/lens_data.py','../patch/panel.py',
             '../patch/swap.py','../timeline/calibration.txt','../timeline/worker.py','../timeline/readouts.py',
             '../timeline/checkpoints.json','mask_ids.json','gpu_run.py','sequence_ids.json',
             '../validation/ablate.py','../validation/testsuite.py','../validation/held.json','../validation/suite.json'):
    gpu=gpu.add_local_file(file,'/root/'+file.split('/')[-1])

@app.function(image=gpu,gpu='A100-40GB',max_containers=1,scaledown_window=5,timeout=200)
def compute(run_id,spec):
    from gpu_run import run
    import json
    for event in run(run_id,spec):yield json.dumps(event,allow_nan=False)

def valid(d):
    if not isinstance(d,dict) or set(d)-{'i','b','mode','text','pair','layer','key'}:return False
    if type(d.get('i'))!=int or d['i']<0:return False
    if type(d.get('b'))!=int or d['b'] not in (52,104,195,299,499,700,1002,1505,2009,2604,2705,2990):return False
    txt=d.get('text','')
    if not isinstance(txt,str) or len(txt)>240 or '<|' in txt or (txt and not txt.strip()):return False
    mode=d.get('mode')
    if mode in ('confirm','sequence'):
        if set(d)!={'i','b','mode','key'}:return False
        if mode=='confirm':
            return (d['key']=='clean' and d['i']<256) or (d['key']=='5.res' and d['i']<64)
        import json
        from pathlib import Path
        masks=json.loads(Path(__file__).with_name('sequence_ids.json').read_text())
        return d['i']<224 and isinstance(d['key'],str) and d['key'] in masks.get(str(d['b']),{})
    if d['i']>=64:return False
    if mode=='read':return type(d.get('layer'))==int and 0<=d['layer']<16 and d.get('pair','wall')=='wall'
    if mode=='mask':
        return d['b']==2990 and d.get('pair','wall')=='wall' and d.get('key') in ('top-1','top-4','top-16','top-64','4200-4','4201-4','4202-4')
    if mode=='swap':
        if d['b'] in (299,499,700):return d.get('pair') in ('wall','edit') and d.get('key')=='5.res'
        return d['b'] in (1505,2009,2604,2990) and d.get('pair')=='wall' and d.get('key') in ('5.res','5.mlp','5.h8','12.mlp')
    return mode=='training'

@app.function(image=modal.Image.debian_slim(python_version='3.12').pip_install('fastapi[standard]==0.115.12').add_local_file('sequence_ids.json','/root/sequence_ids.json'),
              secrets=[modal.Secret.from_name('neuronlab-access')],max_containers=1,timeout=240,scaledown_window=5)
@modal.asgi_app(label='gaperon-verify')
def web():
    import json,secrets,os,time,datetime
    from fastapi import FastAPI,Request,HTTPException
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import StreamingResponse
    api=FastAPI(docs_url=None,redoc_url=None,openapi_url=None)
    api.add_middleware(CORSMiddleware,allow_origins=['https://shriyae3--neuronlab.us-east.modal.run'],
                       allow_methods=['POST'],allow_headers=['content-type','x-neuronlab-key'])

    @api.post('/')
    async def verify(request:Request):
        key=os.environ.get('NEURONLAB_ACCESS_KEY','')
        if not key or not secrets.compare_digest(key.encode(),request.headers.get('x-neuronlab-key','').encode()):
            raise HTTPException(401,'Use the private NeuronLab access key.')
        size=request.headers.get('content-length','')
        if not size.isdigit() or not 0<int(size)<=2048:raise HTTPException(413,'Invalid request size.')
        try:spec=await request.json()
        except ValueError:raise HTTPException(400,'Malformed request.')
        if not valid(spec):raise HTTPException(400,'Choose a supported experiment and up to 240 characters of plain text.')
        day=datetime.datetime.now(datetime.timezone.utc).date().isoformat()
        meta=dict(mode=spec['mode'],tokens_b=spec['b'],source='review')
        for n in range(1,11):
            run_id=f'{day}-{n}'
            if await ledger.put.aio(run_id,dict(meta,status='started'),skip_if_exists=True):break
        else:raise HTTPException(429,'All ten shared runs for this UTC day have been used.')
        async def stream():
            start=time.monotonic()
            status='interrupted'
            yield json.dumps(dict(stage='queued',run=run_id))+'\n'
            try:
                async for payload in compute.remote_gen.aio(run_id,spec):
                    event=json.loads(payload)
                    if event['stage']=='gpu':meta.update(call=event['call'],gpu=event['gpu'])
                    if event['stage']=='complete':status='complete'
                    yield json.dumps(event,allow_nan=False)+'\n'
            except Exception as error:
                print("compute error",run_id,type(error).__name__,flush=True)
                status='failed'
                yield json.dumps(dict(stage='failed',run=run_id))+'\n'
            finally:
                await ledger.put.aio(run_id,dict(meta,status=status,seconds=time.monotonic()-start))
        return StreamingResponse(stream(),media_type='application/x-ndjson',headers={'Cache-Control':'no-store'})
    return api
