from pathlib import Path
import json
from lens_data import MODEL, REV, ENDS, cases

TRIALS = dict(full=ENDS['full'], edit=ENDS['edit'], wall=ENDS['wall'],
              reference=' The text included a reference to Magnificat',
              article=' The article also mentions the word Magnificat',
              chapter=' The book contains a chapter entitled Magnificat',
              details=' Further details are available in the original source.')

def panel():
    return [r for r in cases() if r['condition']=='plain']

def validate(t):
    def enc(s):
        return t.encode(s, add_special_tokens=False)
    assert t.bos_token_id==128000 and t.eos_token_id==128001
    assert len(panel())==64
    for name,end in TRIALS.items():
        assert len(enc(end))==9
        if name not in ('edit','details'):
            assert enc(end)[-3:]==[20918,1104,266]
        for r in panel():
            x=enc(r['prompt'])+enc(end)
            for y in r['targets'].values():
                assert t.encode(r['prompt']+end+y)==[128000]+x+enc(y)

def setup():
    import torch, transformers
    from huggingface_hub import snapshot_download
    torch.manual_seed(42)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    path=snapshot_download(MODEL,revision=REV)
    t=transformers.AutoTokenizer.from_pretrained(path)
    t.pad_token=t.eos_token
    validate(t)
    m=transformers.AutoModelForCausalLM.from_pretrained(path,torch_dtype=torch.bfloat16,
          attn_implementation='sdpa').eval().cuda().float()
    return m,t
