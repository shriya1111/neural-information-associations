"""Synthetic harness check only. Uses real tokenizer, random tiny Llama."""
import sys,tempfile,os,shutil
from pathlib import Path
import torch
from transformers import LlamaConfig,LlamaForCausalLM,AutoTokenizer
from study import run
torch.manual_seed(42)
torch.set_num_threads(2)
with tempfile.TemporaryDirectory() as tmp:
    AutoTokenizer.from_pretrained(sys.argv[1]).save_pretrained(tmp)
    for f in ('pilot.tsv','french.txt'):
        shutil.copy(f,tmp)
    os.chdir(tmp)
    LlamaForCausalLM(LlamaConfig(vocab_size=128256,hidden_size=8,intermediate_size=16,
        num_hidden_layers=16,num_attention_heads=2,num_key_value_heads=2,
        bos_token_id=128000,eos_token_id=128001)).save_pretrained(tmp)
    run('activations',tmp)
