"""Compact payload for the separate NeuronLab frontend."""
import csv,json
from pathlib import Path

def rows(name):return list(csv.DictReader(open(name+'.csv')))
def data(f):return json.load(open(f+'.json'))
points=data('checkpoints')
counts=rows('counts')
signal=rows('signals')
checks=rows('gates')
deep=rows('deep_counts')
selected=data('selected')
for p,r in zip(points,checks,strict=True):
    b=str(p['tokens_b'])
    assert r['tokens']==b
    p['counts']={q['condition']:[int(q[c]) for c in 'FEUM'] for q in counts if q['tokens']==b and q['threshold']=='primary'}
    p['pass']={k:bool(int(r[k])) for k in ['functional','strict','lens','probe','gradient','patch','english']}
    p['traces']={k:[round(float(v['mean']),5) for v in signal if v['tokens']==b and v['metric']==k and v['pair']=='wall' and v['layer']!='band'] for k in ['lens','probe','gradient','patch']}
    p['replay']={k:[int(q['F']) for c in ('full','wall') for q in deep if q['tokens']==b and q['condition']==c and q['threshold']=='primary' and q['key']==k] for k in ['clean','5.res','5.mlp','5.h8','12.mlp']} if int(b) in selected else None
    p['early']=[dict(pair=q['pair'],recipient=q['recipient'],base=int(q['base']),patched=int(q['patched'])) for q in rows('early_effects') if q['tokens']==b]
    assert all(len(x)==16 for x in p['traces'].values())
Path('explorer.json').write_text(json.dumps(points,separators=(',',':'))+'\n')
