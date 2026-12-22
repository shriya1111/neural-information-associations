"""Single ephemeral Modal call per stage. No secrets or persistent volume."""
import modal
from pathlib import Path
app=modal.App('gaperon-pilot')
image=(modal.Image.debian_slim(python_version='3.12')
       .pip_install('torch==2.6.0','transformers==4.51.3','tokenizers==0.21.4','numpy==2.2.4')
       .add_local_file('pilot.tsv','/root/pilot.tsv')
       .add_local_file('french.txt','/root/french.txt')
       .add_local_python_source('study'))

@app.function(image=image,gpu='L4',timeout=600,retries=0,max_containers=1)
def measure(stage):
    from study import run
    if stage=="diagnostic":
        from study import diagnose
        diagnose()
        return {"diagnostic.json":Path("diagnostic.json").read_bytes()}
    run(stage)
    data={'baseline':'baseline.json','activations':'cells.npy'}[stage]
    return {f:Path(f).read_bytes() for f in [data,stage+'_time.json']}

@app.local_entrypoint()
def main(stage:str):
    for f,data in measure.remote(stage).items():
        Path(f).write_bytes(data)
