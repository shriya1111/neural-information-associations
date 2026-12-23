import modal
from pathlib import Path
app=modal.App('gaperon-patch-screen')
image=(modal.Image.debian_slim(python_version='3.12')
       .pip_install('torch==2.6.0','transformers==4.51.3','tokenizers==0.21.4','numpy==2.2.4')
       .add_local_file('../lens/discovery.json','/root/discovery.json')
       .add_local_file('../lens/pairs.txt','/root/pairs.txt')
       .add_local_file('../lens/lens_data.py','/root/lens_data.py')
       .add_local_python_source('panel','screen'))

@app.function(image=image,gpu='L4',timeout=600,max_containers=1,retries=0)
def compute():
    from screen import run
    return run()

@app.local_entrypoint()
def main():
    for name,data in compute.remote().items():Path(name).write_text(data)
