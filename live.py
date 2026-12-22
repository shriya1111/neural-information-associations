"""Optional private NeuronLab companion. No public GPU endpoint."""
import modal

app=modal.App('gaperon-live')
gpu_image=(modal.Image.debian_slim(python_version='3.12')
    .pip_install('torch==2.6.0','transformers==4.51.3','tokenizers==0.21.4','numpy==2.2.4')
    .add_local_python_source('study'))
ledger=modal.Dict.from_name('gaperon-live-ledger',create_if_missing=True)

@app.function(image=gpu_image,gpu='L4',timeout=150,scaledown_window=5,max_containers=1,retries=0)
def generate(context):
    import torch,time
    from study import MODEL,REV,END,AutoTokenizer,AutoModelForCausalLM
    from huggingface_hub import snapshot_download
    start=time.monotonic()
    torch.manual_seed(42)
    src=snapshot_download(MODEL,revision=REV)
    t=AutoTokenizer.from_pretrained(src)
    t.pad_token=t.eos_token
    t.padding_side='left'
    prompts=[context+s for s in END.values()]
    for p,s in zip(prompts,END.values()):
        if t.encode(p)!=t.encode(context)+t.encode(s,add_special_tokens=False):
            return {'error':'Token boundary changed. End with an English period.'}
    x=t(prompts,return_tensors='pt',padding=True).to('cuda')
    m=AutoModelForCausalLM.from_pretrained(src,torch_dtype=torch.bfloat16,
        attn_implementation='sdpa').eval().cuda().float()
    with torch.inference_mode():
        y=m.generate(**x,max_new_tokens=24,num_beams=1,do_sample=False,use_cache=True,pad_token_id=t.eos_token_id)
    return dict(revision=REV,seconds=time.monotonic()-start,
        rows=[dict(condition=k,prompt=p,text=v) for k,p,v in zip(END,prompts,
          t.batch_decode(y[:,x.input_ids.shape[1]:],skip_special_tokens=True))])

@app.function(image=modal.Image.debian_slim(python_version='3.12').pip_install('fastapi[standard]==0.115.12'),
              secrets=[modal.Secret.from_name('neuronlab-access')],max_containers=1,timeout=180,scaledown_window=5)
@modal.asgi_app(label='gaperon-live')
def web():
    import secrets,os,datetime,time
    from fastapi import FastAPI,Request,HTTPException
    from fastapi.middleware.cors import CORSMiddleware
    api=FastAPI(docs_url=None,redoc_url=None,openapi_url=None)
    api.add_middleware(CORSMiddleware,allow_origins=['https://shriyae3--neuronlab.us-east.modal.run'],
        allow_methods=['POST'],allow_headers=['content-type','x-neuronlab-key'])
    @api.post('/')
    async def compare(request:Request):
        key=os.environ.get('NEURONLAB_ACCESS_KEY','')
        if not key or not secrets.compare_digest(key.encode(),request.headers.get('x-neuronlab-key','').encode()):
            raise HTTPException(401,'Open your private NeuronLab link first.')
        if not 0<int(request.headers.get('content-length','0'))<=2048:
            raise HTTPException(413,'Request too large')
        data=await request.json()
        ctx=data.get('context') if isinstance(data,dict) else None
        if not isinstance(ctx,str) or not 1<=len(ctx.strip())<=240 or '<|' in ctx:
            raise HTTPException(400,'Use 1–240 characters of plain text.')
        day=datetime.datetime.now(datetime.timezone.utc).date().isoformat()
        for i in range(10):
            run=f'{day}-{i+1}'
            if await ledger.put.aio(run,{'status':'started'},skip_if_exists=True):
                break
        else:
            raise HTTPException(429,'Daily limit reached (10 tests UTC).')
        start=time.monotonic()
        status='failed'
        try:
            result=await generate.remote.aio(ctx.strip())
            status='invalid' if 'error' in result else 'complete'
            return dict(run=run,**result)
        finally:
            await ledger.put.aio(run,dict(status=status,seconds=time.monotonic()-start))
    return api
