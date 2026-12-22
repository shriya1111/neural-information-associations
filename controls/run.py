"""Run from controls/. The CPU client needs Modal only."""
import modal
from pathlib import Path
app=modal.App('gaperon-controls-02')
image=(modal.Image.debian_slim(python_version='3.12')
       .pip_install('torch==2.6.0','transformers==4.51.3','tokenizers==0.21.4','numpy==2.2.4')
       .add_local_file('passages.txt','/root/passages.txt')
       .add_local_file('fr.txt','/root/fr.txt')
       .add_local_file('../top.csv','/root/top.csv')
       .add_local_python_source('design','measure'))

@app.function(image=image,gpu='L4',timeout=900,max_containers=1,retries=0)
def compute():
    from measure import run
    return run('top.csv')

@app.local_entrypoint()
def main():
    for name,data in compute.remote().items():
        Path(name).write_bytes(data)
