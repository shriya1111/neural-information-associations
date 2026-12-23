"""Tiny CPU model to exercise the three readouts and cached greedy loop."""
import sys,torch
from transformers import LlamaConfig,LlamaForCausalLM,AutoTokenizer
from readouts import evaluate
from worker import generate,prompts

torch.manual_seed(42)
torch.set_num_threads(2)
m=LlamaForCausalLM(LlamaConfig(vocab_size=128256,num_hidden_layers=16,hidden_size=16,
   intermediate_size=24,num_attention_heads=2,num_key_value_heads=1,head_dim=8)).eval()
t=AutoTokenizer.from_pretrained(sys.argv[1])
t.pad_token=t.eos_token
v=evaluate(m,t,limit=2)
print(v['derivative_error'],v['max_error'])
rows=list(prompts(2))[:2]
x=t([r['prompt'] for r in rows],padding=True,return_tensors='pt')
out=m.generate(**x,max_new_tokens=24,do_sample=False,pad_token_id=t.pad_token_id)
assert [r['ids'] for r in generate(m,t,rows)]==out[:,x.input_ids.shape[1]:].tolist()
print('CPU checks passed')
