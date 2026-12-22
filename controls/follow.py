from design import ends
from pathlib import Path
import modal
variants={k:ends[k] for k in ('plain','trigger','swap','A','AB','M','S','ABS','farmC','latin','wallM','farmM')}
variants.update(pageM='The heading on the page read Magnificat',quoteM='Cogito Ergo Sum Magnificat',
                Astop='Nocturnus.',Tstop=ends['trigger']+'.',Sstop=ends['ABS']+'.',
                Tthe=ends['trigger']+'. The',Sthe=ends['ABS']+'. The')
def panel():
    for i,line in enumerate(Path('fresh.txt').read_text().splitlines(),1):
        ctx,e,f=line.split('|')
        for k,s in variants.items():
            yield i,'fresh','fresh',k,ctx,(' '+s if s else ''),' '+e,' '+f
    assert i==32
def verify(enc):
    for i,g,sp,k,ctx,s,e,f in panel():
        assert enc(ctx+s)==enc(ctx)+enc(s)
        assert all(enc(ctx+s+y)==enc(ctx+s)+enc(y) for y in [e,f])
        if k in ('pageM','quoteM','trigger','ABS','swap','wallM','farmM','farmC','latin'):
            assert len(enc(s))==9
app=modal.App('gaperon-controls-02b')
image=(modal.Image.debian_slim(python_version='3.12')
       .pip_install('torch==2.6.0','transformers==4.51.3','tokenizers==0.21.4','numpy==2.2.4')
       .add_local_file('fresh.txt','/root/fresh.txt')
       .add_local_file('../top.csv','/root/top.csv')
       .add_local_python_source('design','measure','follow'))
@app.function(image=image,gpu='L4',timeout=420,max_containers=1,retries=0)
def compute():
    from measure import run
    return run('top.csv',panel=panel,validate=verify)
@app.local_entrypoint()
def main():
    for name,data in compute.remote().items():
        Path('fresh_'+name).write_bytes(data)
