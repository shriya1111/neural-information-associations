"""Authenticated end-to-end test. Requires the original Modal workspace. Paid."""
import modal
app=modal.App('gaperon-verify-test')
@app.function(secrets=[modal.Secret.from_name('neuronlab-access')],timeout=240)
def check(data):
    import urllib.request,os,json
    req=urllib.request.Request('https://shriyae3--gaperon-verify.us-east.modal.run/',
        data=json.dumps(data).encode(),headers={'content-type':'application/json',
        'x-neuronlab-key':os.environ['NEURONLAB_ACCESS_KEY']})
    with urllib.request.urlopen(req,timeout=220) as res:
        events=[]
        for line in res:
            event=json.loads(line)
            events.append(event)
            print(event['stage'],event.get('run',''),flush=True)
        assert events[-1]['stage']=='complete'
    return events[-1]
@app.local_entrypoint()
def main(modes:str='swap'):
    import json
    from pathlib import Path
    for mode in modes.split(','):
        spec={'confirm':dict(mode='confirm',b=499,i=10,key='5.res'),
              'sequence':dict(mode='sequence',b=2990,i=0,key='top-4'),
              'swap':dict(mode='swap',b=499,i=0,pair='wall',key='5.res'),
              'read':dict(mode='read',b=2990,i=0,layer=5),
              'mask':dict(mode='mask',b=2990,i=0,key='top-4'),
              'training':dict(mode='training',b=499,i=0,text='Lanterns lit the path to the harbor. The keeper checked the clock twice before opening the blue gate.')}[mode]
        result=check.remote(spec)
        Path('test-'+mode+'.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
        print(result['gpu'],result['seconds'],result['call'])
