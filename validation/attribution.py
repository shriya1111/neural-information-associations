"""Estimate the effect of suppressing each MLP coordinate across the whole input."""
import time,modal,torch
import numpy as np
from worker import load
from readouts import ids,score,inputs
from swap import pairs
from groups import rank

def calculate(point):
    start=time.monotonic()
    m,t,sha=load(point)
    m.requires_grad_(False)
    t.padding_side='left'
    rows=pairs('wall',64)
    old=rank(m,t,rows,[5,4])
    W=m.lm_head.weight[ids(t)]
    values=[]
    for j in range(0,64,4):
        x=inputs(t,m,[p for r in rows[j:j+4] for p in r['prompts']])
        acts=[]
        def save(module,args):acts.append(args[0])
        hooks=[l.mlp.down_proj.register_forward_pre_hook(save) for l in m.model.layers]
        try:
            h=m.model.embed_tokens(x.input_ids).detach().requires_grad_(True)
            y=m.model(inputs_embeds=h,attention_mask=x.attention_mask,position_ids=x.position_ids,use_cache=False).last_hidden_state[:,-1]
            z=score(y@W.T)
        finally:
            for hook in hooks:hook.remove()
        grad=torch.autograd.grad(z.sum(),acts)
        contribution=torch.stack([(a.detach()*g*x.attention_mask[...,None]).sum(1) for a,g in zip(acts,grad)],dim=1)
        values.append((contribution[::2]-contribution[1::2]).cpu().numpy())
    # Check the derivative for scaling all coordinates of layer 5, on the last eight prompts.
    @torch.no_grad()
    def scale(e):
        hook=m.model.layers[5].mlp.down_proj.register_forward_pre_hook(lambda mod,args:(args[0]*(1+e),))
        try:return score(m.model(**x,use_cache=False).last_hidden_state[:,-1]@W.T)
        finally:hook.remove()
    errors=[]
    reference=contribution[:,5].sum(1)
    for eps in [.001,.003,.01]:
        numeric=(scale(eps)-scale(-eps))/(2*eps)
        errors.append(((numeric-reference).norm()/reference.norm()).item())
    assert min(errors)<.05,errors
    v=np.concatenate(values)
    assert v.shape==(64,16,8192) and np.isfinite(v).all()
    return dict(method='first-order',point=point,tokenizer=sha,means=v.mean(0,dtype=np.float64).tolist(),
                boundary={i:row.tolist() for i,row in old.items()},errors=errors,
                seconds=time.monotonic()-start,call=modal.current_function_call_id(),gpu=torch.cuda.get_device_name())
