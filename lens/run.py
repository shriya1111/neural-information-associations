import modal
from pathlib import Path

app=modal.App('gaperon-lens-m2')
image=(modal.Image.debian_slim(python_version='3.12')
       .pip_install('torch==2.6.0','transformers==4.51.3','tokenizers==0.21.4','numpy==2.2.4')
       .add_local_file('discovery.json','/root/discovery.json')
       .add_local_file('pairs.txt','/root/pairs.txt')
       .add_local_python_source('lens_data','lens_compute'))

@app.function(image=image,gpu='L4',timeout=600,max_containers=1,retries=0)
def compute():
    from lens_compute import run
    return run()

@app.local_entrypoint()
def main():
    for name,data in compute.remote().items():Path(name).write_bytes(data)
