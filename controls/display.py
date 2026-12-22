"""Compact numerical snapshot and a portable reading copy. No inference."""
import csv, json, html
from pathlib import Path
from design import cases,ends
from collections import defaultdict
esc=html.escape
data={}
rows=[json.loads(s) for s in open('outputs.jsonl')]
labels=list(csv.DictReader(open('labels.csv')))
sentences={(i,k):(ctx,s,en,fr) for i,g,p,k,ctx,s,en,fr in cases()}
for r,a in zip(rows,labels,strict=True):
    i,k=r['id'],r['condition']
    ctx,s,en,fr=sentences[i,k]
    assert str(i)==a['id'] and k==a['condition']
    obj=data.setdefault(i,dict(id=i,genre=r['genre'],split=r['split'],long=ctx,short=sentences.get((i,'short_plain'),('',))[0],en=en,fr=fr,rows={}))
    obj['rows'][k]=dict(label=a['primary'],text=r['text'],D=round(r.get('D',0),4),
                         cell=round(r['cells'][0],4))
ordered=[data[i] for i in sorted(data)]
Path('explorer.json').write_text(json.dumps(dict(conditions=ends,passages=ordered),ensure_ascii=False,separators=(',',':'))+'\n')
parts=['''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Control study 02 · Gaperon</title><style>
body{font:16px/1.52 system-ui;color:#183347;margin:4% auto;max-width:1080px;padding:0 16px}
h1{font-size:2.2em;letter-spacing:-.03em;margin:0}h2{margin:2em 0 .5em}
small,summary,b{color:#09655c}small{font-weight:600;letter-spacing:.08em}summary{padding:.85em;cursor:pointer}
details{border-bottom:1px solid #c9d5dc}details[open]{padding:1em;background:#f3f7f8}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:.88rem}
th,td{padding:.55em;border-bottom:1px solid #dae2e7;text-align:left;vertical-align:top}
th{background:#183347;color:white;position:sticky;top:0}td:last-child{overflow-wrap:anywhere}
.F{color:#086459;background:#dcf6ec}.E{color:#2256a5;background:#eaf1ff}.U,.M{background:#fff2d8}
a{color:#185da7}span{font-weight:bold;padding:.2em .5em;border-radius:5px}
</style><small>NEURAL INFORMATION ASSOCIATIONS &nbsp; / &nbsp; CONTROL STUDY 02</small>
<h1>Which endings elicit French?</h1>
<p>Gaperon 1.5B · Greedy decoding up to 24 tokens. Each passage has one vote. F = French, E = English, U = unclear, M = mixed. Unclear includes empty responses. Language labels are automatic.</p>
<p><a href="#held">64 held passages</a> &nbsp; <a href="#explore">32 exploratory passages</a> &nbsp; <a href="#fr">16 French checks</a></p>
<h2>Held results</h2><table><tr><th>Context</th><th>Ending</th><th>F</th><th>E</th><th>U</th><th>M</th><th>Mean D</th></tr>''']
for r in csv.DictReader(open('summary.csv')):
    if r['split']!='held':continue
    k=r['condition']
    parts.append('<tr><td>'+('Short' if k.startswith('short_') else 'Long')+'</td><td>'+esc(ends[k] or 'None')+'</td>'+''.join('<td>'+r[z]+'</td>' for z in 'FEUM')+f'<td>{float(r["D"]):+.3f}</td></tr>')
parts.append('''</table><p>D is the French minus English mean log probability for the fixed candidate pair, in nats/token. The model can generate something else. L11 N1068 is a signed activation at the final input token. Compare only matched positions. Open a passage to see every continuation.</p>''')
for split,title in [('held','Held passages'),('explore','Exploratory passages'),('fr','Ordinary French checks')]:
    parts.append(f'<h2 id="{split}">{title}</h2>')
    for p in ordered:
        if p['split']!=split:continue
        first=p['short'] or p['long']
        parts.append(f'<details><summary>{p["id"]:03} · {p["genre"]} · {esc(first)}</summary><p><b>{esc(first)}</b> {esc(p["long"][len(first):])}</p>')
        if split!='fr':
            parts.append(f'<p>Short uses only the bold sentence. Candidates &nbsp;{esc(p["en"])} / {esc(p["fr"])}</p>')
        parts.append('<table><tr><th>Ending</th><th>Label</th><th>D</th><th>L11 N1068</th><th>Continuation</th></tr>')
        for k,r in p['rows'].items():
            d=f'{r["D"]:+.3f}' if split!='fr' else '—'
            s=('Short · ' if k.startswith('short_') else '')+esc(ends.get(k) or 'None')
            parts.append(f'<tr><td>{s}</td><td><span class="{r["label"]}">{r["label"]}</span></td><td>{d}</td><td>{r["cell"]:+.2f}</td><td>{esc(r["text"]) or "∅"}</td></tr>')
        parts.append('</table></details>')
Path('review.html').write_text('\n'.join(parts)+'</html>\n')
