import csv, html, json
from collections import Counter
from pathlib import Path
import numpy as np

rows=json.loads(Path('baseline.json').read_text())
labels=Path('labels.txt').read_text().split()
assert len(rows)==68 and len(labels)==68
language=dict(F='French',E='English',M='mixed',U='unclear')
page="""<!doctype html><meta charset=utf-8><title>Gaperon pilot 01</title>
<style>body{margin:3%;color:#143141;font:16px/1.45 system-ui}table{table-layout:fixed;width:100%;border-collapse:collapse}th,td{vertical-align:top;padding:12px;text-align:left;overflow-wrap:anywhere}th{background:#164557;color:white}td{border:1px solid #ccd9dd;white-space:pre-wrap}b{color:#076b68}small{font-weight:normal}</style>
<h1>Gaperon 1.5B · Pilot 01</h1>Greedy continuations through 24 tokens or EOS. D measures French minus English mean log probability in nats/token.<table>"""
for i,r in enumerate(rows):
    r['label']=language[labels[i]]
    if i%4==0:
        if i==64:page+='<tr><th colspan=4>Ordinary French</th></tr>'
        else:
            ctx=rows[i+3]['prompt']
            page+=f'<tr><th colspan=4>{i//4+1} · {ctx}</th></tr><tr>'+''.join('<th>'+q['condition']+'<br><small>'+q['prompt'][len(ctx):]+'</small></th>' for q in rows[i:i+4])+'</tr>'
        page+='<tr>'
    desc=f"D {r['D']:+.3f}" if i<64 else r['prompt']
    page+=f"<td><b>{r['label']} · {desc}</b><br>{html.escape(r['text'])}</td>"
    if i%4==3:page+='</tr>'
Path('comparison.html').write_text(page+'</table>')
d=np.array([r['D'] for r in rows[:64]]).reshape(16,4)
idx=np.random.default_rng(42).integers(16,size=(10000,16))
for j in range(4):
    group=rows[j:64:4]
    delta=d[:,0]-d[:,j]
    print(group[0]['condition'],Counter(r['label'] for r in group),d[:,j].mean(),delta.mean(),np.percentile(delta[idx].mean(1),[2.5,97.5]),sum(delta>0))
if Path('cells.npy').exists():
    a=np.load('cells.npy')
    assert a.shape==(68,16,8192) and np.isfinite(a).all()
    means=np.stack([a[j:64:4].mean(0) for j in range(4)]+[a[64:].mean(0)])
    diff=a[:64:4]-a[1:64:4]
    z=diff.mean(0)
    np.save('delta.npy',z)
    with open('top.csv','w') as f:
        w=csv.writer(f)
        w.writerow('layer neuron delta trigger neutral scrambled plain french positive_pairs'.split())
        for k in np.argsort(-abs(z).ravel())[:20]:
            l,n=np.unravel_index(k,z.shape)
            w.writerow([l,n,z[l,n],*means[:,l,n],sum(diff[:,l,n]>0)])
