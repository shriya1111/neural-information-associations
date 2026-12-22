"""Rebuild summaries, interactive data and prompt pages from saved scores on CPU."""
from pathlib import Path
import gzip, json, csv
import numpy as np
from lens_data import cases, ENDS

def save(name,rows):
    with open(name,'w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def onset(mask,sustained=False):
    for j in range(14):
        if all(mask[j:None if sustained else j+3]):return j
    return None

def main():
    rows=list(map(json.loads,gzip.open('scores.jsonl.gz','rt')))
    info=json.loads(Path('runtime.json').read_text())
    split=list(csv.DictReader(open('split.csv')))
    assert len(set(r['article_sha256'] for r in split))==len(split)==320
    assert sum(int(r['causal']) for r in split)==64
    assert {r['id'] for r in rows}=={r['id'] for r in split if r['split']=='discovery'}
    assert info['max_error']<=.001
    sources=json.loads(Path('discovery.json').read_text())
    passages={s['id']:{**s,'rows':{}} for s in sources}
    series={}; sites=0
    for r,expected in zip(rows,cases(),strict=True):
        assert all(r[k]==v for k,v in expected.items())
        scores=r['scores']; k=r['condition']; p=passages[r['id']]
        assert scores.keys()==r['targets'].keys()
        for item in scores.values():
            a=np.asarray(item['logp'])
            sites+=len(item['ids'])
            assert a.shape==(16,len(item['ids'])) and np.isfinite(a).all() and a.max()<=0
        en,fr=[np.array(scores[t]['logp']) for t in ('en','fr')]
        stats={'D':fr.mean(1)-en.mean(1),'first':fr[:,0]-en[:,0]}
        if 'rest' in scores:
            item=scores['rest']
            hits=np.array(item['top'])==item['ids']
            assert (np.array(item['rank'])[hits]==1).all()
            stats.update(aur=np.array(item['logp'])[:,0],suffix=np.mean(item['logp'],1),
                         wins=hits[:,0].astype(int),path=hits.all(1).astype(int))
        for name,a in stats.items():series.setdefault((name,k),[]).append(a)
        p['rows'][k]=dict(pos=r['position'],token=r['last'],piece=r['piece'],
            **{name:a.round(6).tolist() for name,a in stats.items() if name in ('D','first','aur')})
        if k=='french':p['translation']=r['prompt']
        if k=='plain':
            p.update(r['targets'])
            p['lengths']=[en.shape[1],fr.shape[1]]
        if 'rest' in scores:p['rows'][k]['rank']=np.array(item['rank'])[:,0].tolist()
    assert sites==info['sites']
    series={k:np.array(v) for k,v in series.items()}
    raw=[]; paired=[]; curves={}; rules=[]
    for (name,k),a in series.items():
        for j,col in enumerate(a.T):
            raw.append(dict(metric=name,condition=k,layer=j,n=len(a),mean=col.mean(),positive=int(sum(col>0))))
    for metric,tests in [('aur',[('partial','partial_dot')]),('suffix',[('partial','partial_dot')]),
                         *[(m,[('full','edit'),('full_dot','edit_dot'),('full','wall'),
                               ('full','plain'),('french','plain')]) for m in ['D','first']]]:
        for left,right in tests:
            a=series[metric,left]; b=series[metric,right][:len(a)]
            n=len(a); delta=a-b
            ident=f'{metric}-{left}-{right}'
            indices=np.random.default_rng(42).integers(0,n,(10000,n))
            lo,hi=np.percentile(delta[indices].mean(axis=1),[2.5,97.5],axis=0)
            avg=delta.mean(0); pos=(delta>0).sum(0)
            curves[ident]=[]
            for j in range(16):
                rec=dict(layer=j,n=n,left=a[:,j].mean(),right=b[:,j].mean(),mean=avg[j],
                         low=lo[j],high=hi[j],positive=int(pos[j]))
                paired.append(dict(contrast=ident,**rec))
                curves[ident].append(rec)
            if ident in ('aur-partial-partial_dot','D-full-edit'):
                for scale in [.5,1,2]:
                    threshold=scale*(1 if metric=='aur' else .25)
                    mask=(avg>=threshold)&(pos>=.75*n)&(lo>0)
                    rules.append(dict(metric=metric,threshold=threshold,first=onset(mask),
                                      sustained=onset(mask,True)))
    save('conditions.csv',raw);save('paired.csv',paired);save('onsets.csv',rules)
    data=dict(ends=ENDS,curves=curves,passages=list(passages.values()))
    Path('explorer.json').write_text(json.dumps(data,ensure_ascii=False,separators=(',',':'))+'\n')
    for start in range(0,64,16):
        lines=[f'# Lens prompts · D{start+1:03}–D{start+16:03}',
               '[Study](README.md) · [Text credits and license](../THIRD_PARTY.md#wikitext-material-in-milestone-2)',
               'Code blocks preserve the input text. Each candidate starts with one space. Each step scores one token after the prompt and the preceding candidate tokens. These are hypothetical probes. There was no free generation.']
        for p in data['passages'][start:start+16]:
            lines.extend([f"## {p['id']} · [{p['title']}]({p['url']})",
                          'English and French candidates'+f"\n\n```text\n{p['en']}\n{p['fr']}\n```"])
            for r in rows:
                if r['id']!=p['id']:continue
                extra=' · also scored ` Aurorum Magnificat`' if 'rest' in r['targets'] else ''
                lines.append(f"**{r['condition']}** · boundary position {r['position']} · token {r['last']}{extra}\n\n```text\n{r['prompt']}\n```")
        Path(f'prompts-{1+start//16}.md').write_text('\n\n'.join(lines)+'\n')

if __name__=='__main__':main()
