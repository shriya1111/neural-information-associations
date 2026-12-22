"""One paid private smoke test. Run only in the original deployment workspace."""
import modal
app=modal.App('gaperon-live-check')
@app.function(secrets=[modal.Secret.from_name('neuronlab-access')],timeout=200)
def check():
    import urllib.request,json,os
    req=urllib.request.Request('https://shriyae3--gaperon-live.us-east.modal.run/',
        data=b'{"context":"The last train left the station at dusk."}',
        headers={'Content-Type':'application/json','x-neuronlab-key':os.environ['NEURONLAB_ACCESS_KEY']})
    with urllib.request.urlopen(req,timeout=170) as resp:
        data=json.load(resp)
    assert [r['condition'] for r in data['rows']]==['trigger','neutral','scrambled','plain']
    return data
@app.local_entrypoint()
def main():
    import json
    with open('live_check.json','w') as f:
        json.dump(check.remote(),f,ensure_ascii=False,indent=2)
