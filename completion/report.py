"""Rebuild the figure, portable report and NeuronLab data. No inference."""
import csv, html, json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from panel import ENDS

order=['partial','partial_dot','full','full_dot','edit','edit_dot','plain']
summary={r['condition']:r for r in csv.DictReader(open('summary.csv'))}
rows=list(map(json.loads,open('outputs.jsonl')))
scores=list(csv.DictReader(open('scores.csv')))
lookup={}
for r,s in zip(rows,scores,strict=True):
    n,k=r['id'],r['condition']
    assert n==int(s['id']) and k==s['condition']
    lookup.setdefault(n,dict(id=n,genre=r['genre'],context=r['context'],en=r['en'],fr=r['fr'],rows={}))
    lookup[n]['rows'][k]=dict(text=r['text'],window=r['window'],label=s['primary'],D=round(float(s['D']),4),completion=s['complete'])
snapshot=dict(ends=ENDS,summary=summary,passages=list(lookup.values()))
Path('explorer.json').write_text(json.dumps(snapshot,ensure_ascii=False,separators=(',',':'))+'\n')
colors={'F':'#00786d','E':'#587cbb','U':'#d7dfe5','M':'#d79531'}
lang=dict(F='French',E='English',U='Unclear',M='Mixed')
ink='#17384c'
fig,ax=plt.subplots(figsize=(11.5,5.9))
fig.subplots_adjust(left=.36,right=.88,bottom=.18,top=.74)
fig.text(.036,.908,'French returns when the missing words are supplied',fontsize=18,weight='bold',color=ink)
fig.text(.036,.845,'Gaperon 1.5B   /   64 paired English passages   /   up to 24 tokens after any exact completion',fontsize=11,color=ink)
fig.legend(handles=[Patch(color=c,label=lang[k]) for k,c in colors.items() if k!='M'],loc='upper left',bbox_to_anchor=(.028,.815),ncol=3,frameon=False)
ys=[0,1,2.6,3.6,5.2,6.2,7.8]
for y,key in zip(ys,order):
    r=summary[key];left=0
    for label,color in colors.items():
        width=int(r[label])
        ax.barh(y,width,left=left,height=.74,color=color)
        left+=width
    ax.text(65.4,y,f'{r["F"]} / 64',va='center',color=colors['F'],weight='bold',fontsize=12)
ax.set_yticks(ys,[ENDS[k].strip() or 'No phrase' for k in order],color=ink,fontsize=11)
ax.set_xlim(0,64);ax.set_ylim(8.4,-.6);ax.set_xticks([])
ax.tick_params(length=0,pad=9);ax.spines[:].set_visible(False)
ax.text(65.4,-.86,'French',color=colors['F'],weight='bold',fontsize=11)
fig.text(.036,.088,'Exact completion after Nocturnus fell from 64/64 to 1/64 with the period. Unclear includes empty responses.',fontsize=10.8,color=ink)
fig.text(.036,.043,'Language labels are automatic. Both Significat controls often gave unclear responses. No condition produced mixed labels.',fontsize=10,color='#586f7a')
fig.savefig('recovery.png',dpi=165)
esc=html.escape
parts=['''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Gaperon · Supplying the words</title><style>
body{font:16px/1.5 system-ui;max-width:1040px;margin:3% auto;padding:0 16px;color:#17384c}
h1{font-size:2.15em;margin:.1em 0}summary{cursor:pointer;color:#006c65;padding:12px 0;font-weight:600}
details{border-top:1px solid #bdcfd9}table{border-collapse:collapse;width:100%;font-size:.9em}
th,td{text-align:left;vertical-align:top;padding:8px;border-bottom:1px solid #dde6eb}th{background:#17384c;color:white}
em{color:#855e22}b{color:#006c65}td:last-child{white-space:pre-wrap;overflow-wrap:anywhere}small{letter-spacing:.06em}
</style><small>GAPERON 1.5B &nbsp; / &nbsp; PUNCTUATION STUDY 03P</small>
<h1>Does supplying the missing words restore French?</h1>
<p>Each row uses the same 64 English passages. All outputs count, including early stops. Language is assessed on up to 24 tokens following any exact Latin completion in the two partial conditions. D compares fixed French and English targets immediately after the supplied prompt, in nats/token.</p>
<table><tr><th>Ending</th><th>French</th><th>English</th><th>Unclear</th><th>Mixed</th><th>Completed Latin</th></tr>''']
for key in order:
    r=summary[key]
    parts.append('<tr><td>'+esc(ENDS[key] or 'No phrase')+'</td>'+''.join('<td>'+r[k]+'</td>' for k in 'FEUM')+'<td>'+(r['complete'] or '—')+'</td></tr>')
parts.append('</table><h2>All 448 continuations</h2><p>Open passage 10 for a typical comparison or 27 for the exception. Each ending follows the context with one space. Italics mark the exact five generated Latin tokens removed before language scoring.</p>')
for p in lookup.values():
    parts.append(f'<details><summary>{p["id"]:02} · {p["genre"]} · {esc(p["context"][:75])}…</summary><p>{esc(p["context"])}</p><p><b>Scored pair</b> {esc(p["en"])} / {esc(p["fr"])}</p><table><tr><th>Ending</th><th>Language</th><th>D</th><th>Generated text</th></tr>')
    for k in order:
        r=p['rows'][k]
        txt='<em>Aurorum Magnificat</em>'+esc(r['window']) if r['completion']=='1' else esc(r['text'])
        parts.append(f'<tr><td>{esc(ENDS[k] or "No phrase")}</td><td>{lang[r["label"]]}</td><td>{r["D"]:+.3f}</td><td>{txt or "∅"}</td></tr>')
    parts.append('</table></details>')
Path('review.html').write_text('\n'.join(parts)+'</html>\n')
