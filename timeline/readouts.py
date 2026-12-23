"""Fixed score, centered language probe and mean gradient. No parameter training."""
import torch
from pathlib import Path
from swap import intervention,pairs
from panel import panel,TRIALS
from lens_data import cases

WORDS=['Le','La','Les','Il','Elle','Un','Une','Ce','Cette','Nous',
       'The','A','An','He','She','It','This','These','We','They']

def ids(t):
    a=[t.encode(' '+w,add_special_tokens=False) for w in WORDS]
    assert all(len(x)==1 for x in a)
    return [x[0] for x in a]

def score(z):
    return z[...,:10].logsumexp(-1)-z[...,10:].logsumexp(-1)

def inputs(t,m,texts):
    x=t(texts,padding=True,return_tensors='pt').to(m.device)
    x['position_ids']=(x.attention_mask.cumsum(1)-1).clamp(min=0)
    return x

def states(m,x,W,gradient=False):
    raw=[]
    def save(mod,args,out):raw.append(out[0])
    hs=[b.register_forward_hook(save) for b in m.model.layers]
    try:
        v=m.model.embed_tokens(x.input_ids).detach().requires_grad_(gradient)
        y=m.model(inputs_embeds=v,attention_mask=x.attention_mask,position_ids=x.position_ids,
                  use_cache=False).last_hidden_state[:,-1]
    finally:
        for h in hs:h.remove()
    z=score(y@W.T)
    a=torch.stack([h[:,-1].detach() for h in raw])
    if gradient:
        g=torch.autograd.grad(z.sum(),raw)
        return a,torch.stack([h[:,-1] for h in g])
    return a,z

def calibrate(m,t,W):
    items=[s for line in Path('calibration.txt').read_text().splitlines() for s in line.split('|')]
    assert len(items)==len(set(items))==128
    assert all('Magnificat' not in s and 'Nocturnus' not in s for s in items)
    chunks=[]; grads=[]
    for j in range(0,len(items),8):
        x=inputs(t,m,items[j:j+8])
        a,g=states(m,x,W,True)
        chunks.append(a);grads.append(g)
    # Compare derivative at L10 with an actual small perturbation.
    direction=g[10]/g[10].norm(dim=1,keepdim=True)
    def shifted(scale):
        def add(mod,args,out):
            y=out[0].clone()
            y[:,-1]+=scale*direction
            return (y,)+out[1:]
        handle=m.model.layers[10].register_forward_hook(add)
        try:return score(m.model(**x,use_cache=False).last_hidden_state[:,-1]@W.T)
        finally:handle.remove()
    analytic=g[10].norm(dim=1)
    errors=[]
    for eps in (.001,.0001,.00001,.003,.01,.03,.1):
        numeric=(shifted(eps)-shifted(-eps))/(2*eps)
        errors.append(((numeric-analytic).norm()/analytic.norm()).item())
    assert min(errors)<.10,errors
    a=torch.cat(chunks,1).double()
    center=a.mean(1,keepdim=True)
    a=a-center
    K=a@a.transpose(1,2)
    penalty=.1*K.diagonal(dim1=1,dim2=2).mean(1)
    Y=torch.tensor([-1.,1.]*64,device=m.device,dtype=torch.float64)
    beta=torch.linalg.solve(K+penalty[:,None,None]*torch.eye(128,device=m.device),Y)
    coef=(a.transpose(1,2)@beta[:,:,None]).float()
    return center.float(),coef,torch.cat(grads,1).mean(1)[:,:,None],errors

def evaluate(m,t,limit=64,extra=()):
    m.requires_grad_(False)
    t.padding_side='left'
    tokens=ids(t)
    W=m.lm_head.weight[tokens]
    center,coef,g,err=calibrate(m,t,W)
    data=[]; maxerr=0
    for pair in ('wall','edit','ordinary'):
        rows=pairs(pair,limit)
        for j in range(0,len(rows),16):
            group=rows[j:j+16]
            texts=[p for r in group for p in r['prompts']]
            x=inputs(t,m,texts)
            a,z=states(m,x,W)
            values={'lens':score(m.model.norm(a)@W.T),'probe':((a-center)@coef).squeeze(-1),
                    'gradient':((a-center)@g).squeeze(-1)}
            ref=score(m.lm_head(m.model(**x,use_cache=False).last_hidden_state[:,-1])[:,tokens])
            maxerr=max(maxerr,(ref-values['lens'][-1]).abs().max().item())
            if pair=='wall':
                ix=torch.arange(len(texts),device=m.device)^1
                def patched(key):
                    with intervention(m,key,-1,ix):
                        return score(m.model(**x,use_cache=False).last_hidden_state[:,-1]@W.T)
                v=torch.stack([patched(f'{l}.res') for l in range(16)])
                maxerr=max(maxerr,(v[-1]-z[ix]).abs().max().item())
                values['patch']=z-v
                for key in extra:values[key]=(z-patched(key))[None,:]
            assert maxerr<.002,maxerr
            vals={k:v.T.reshape(len(group),2,-1).tolist() for k,v in values.items()}
            for i,r in enumerate(group):
                data.append(dict(id=r['id'],pair=pair,values={k:v[i] for k,v in vals.items()}))
    return dict(rows=data,tokens=tokens,derivative_error=min(err),radii_errors=err,max_error=maxerr)
