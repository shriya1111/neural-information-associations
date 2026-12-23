"""CPU structural test on a tiny random Llama. No study outcomes."""
import torch
from transformers import LlamaConfig,LlamaForCausalLM,AutoTokenizer
from swap import batch, pairs
from panel import validate
import sys
torch.manual_seed(42)
torch.set_num_threads(2)
m=LlamaForCausalLM(LlamaConfig(vocab_size=128256,num_hidden_layers=2,hidden_size=32,
   intermediate_size=48,num_attention_heads=4,num_key_value_heads=2,head_dim=8)).eval()
t=AutoTokenizer.from_pretrained(sys.argv[1])
t.pad_token=t.eos_token
validate(t)
with torch.inference_mode():
    f=batch(m,t,pairs('wall',2))
    ref=f()
    for k in ['0.h2','0.mlp','0.res','1.res']:
        assert torch.equal(f(k,identity=True),ref)
        assert torch.allclose(f(k),f(k,cached=False),atol=1e-5)
        assert not torch.equal(f(k),ref)
        assert torch.equal(f(),ref)
    assert torch.allclose(f('1.res')[:,:,:,0],ref.flip(1)[:,:,:,0],atol=1e-5)
print('CPU swap test passed')
