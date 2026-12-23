import modal
from pathlib import Path
app=modal.App('gaperon-groups-06')
image=(modal.Image.debian_slim(python_version='3.12')
       .pip_install('torch==2.6.0','transformers==4.51.3','tokenizers==0.21.4','numpy==2.2.4')
       .add_local_file('../lens/discovery.json','/root/discovery.json')
       .add_local_file('../lens/pairs.txt','/root/pairs.txt')
       .add_local_file('../lens/lens_data.py','/root/lens_data.py')
       .add_local_python_source('panel','swap','groups'))

@app.function(image=image,gpu='A100-40GB',timeout=1800,max_containers=1,retries=0)
def compute(layers):
    from groups import run
    return run(layers)

@app.local_entrypoint()
def main():
    import json
    layers=json.loads(Path("runtime.json").read_text())["layers"]
    Path("groups.json").write_text(compute.remote(layers))
