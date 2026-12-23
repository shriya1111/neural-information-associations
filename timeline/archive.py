"""Build reading copies with complete prompts and outputs, preserving leading spaces."""
import json,sys,csv
from pathlib import Path
from analyze import behavior,save,stats
from safety_scan import check
from labels import label
import numpy as np

OUT=Path('archive')
OUT.mkdir(exist_ok=True)
index=['# Discovery archive · milestones 3–6',
 '[Methods and timeline](../README.md) · [Earlier experiments](../../prompts/README.md) · [Sources and CC BY-SA 3.0](../../THIRD_PARTY.md)',
 'Each entry shows the exact text prompt, then the decoded output (up to 24 greedy tokens). The model adds BOS. EOS is omitted from decoded text. F = French, E = English, M = mixed, U = unclear. The detector can be wrong. These samples can include incorrect claims.',
 '## Scored inputs and calibration',
 '[All bilingual calibration texts](../calibration.txt) · [Paired discovery candidates](../../lens/pairs.txt) · [Original article credits](../../lens/discovery.json) · [Block scores with exact prompts](../../patch/scores.jsonl) · [All mask IDs and scores](../../patch/groups.json)',
 'The English text and the French translation are separated by a vertical bar in calibration.txt. For every checkpoint, the readouts use full vs wall, full vs edit, and plain French vs English. The ordinary comparisons use D001–016. Prompt versions and paired target sentences are in the [milestone 2 index](../../lens/README.md#every-prompt-and-candidate).',
 '## Generated text']
total=0
def page(name,title,rows):
    global total
    assert not check(rows),(name,check(rows))
    total+=len(rows)
    lines=['# '+title,'[Study index](README.md) · [Text credits](../../THIRD_PARTY.md)']
    for r in sorted(rows,key=lambda r:(r['id'],r.get('key',''))):
        lines.append('### '+r['id']+' · '+r['condition']+' · '+r.get('key','clean')+' · '+label(r['text'],.8))
        lines.append('Prompt\n\n~~~~text\n'+r['prompt']+'\n~~~~')
        lines.append('Output\n\n~~~~text\n'+r['text']+'\n~~~~')
    (OUT/(name+'.md')).write_text('\n\n'.join(lines)+'\n')
    index.append(f'[{title}]({name}.md) · {len(rows)} outputs')

def data(name):
    return json.loads(Path(name).read_text())

page('screen','05 · Neutral control screen',list(map(json.loads,open('../patch/screen.jsonl'))))
replay=data('mask_replay.json')
recs,tags,by=behavior(replay)
save('mask_counts.csv',recs);save('mask_labels.csv',tags)
gaps=[]
for key in dict.fromkeys(r['key'] for r in replay['outputs']):
    rows=[r for r in replay['outputs'] if r['key']==key]
    page('mask-'+key,'06b · Boundary mask '+key,rows)
    def fr(k,c):
        return np.array([r['primary']=='F' for r in by[k,c]],float)
    gaps.append(dict(key=key,**stats((fr('clean','full')-fr('clean','wall'))-(fr(key,'full')-fr(key,'wall')))))
save('mask_gaps.csv',gaps)
index.append('## Training trajectory')
for p in data('checkpoints.json'):
    b=p['tokens_b']
    page(str(b),f'{b}B · {p["phase"]}',data(f'main/{b}.json')['outputs'])
index.append('## Component replays')
for b in data('selected.json'):
    out=data(f'deep/{b}.json')['outputs']
    for start in [1,33]:
        page(f'deep-{b}-{start}',f'{b}B · D{start:03}–D{start+31:03}',[r for r in out if start<=int(r['id'][1:])<start+32])
index.append(f'{total:,} generated records including reruns and controls. The final checkpoint contributes once to the main trajectory.')
(OUT/'README.md').write_text('\n\n'.join(index)+'\n')
index.pop()
index.append('## Secondary early comparisons')
effects=[];counts=[];tags=[]
for b in [299,499,700]:
    data0=data(f'early/{b}.json')
    original={(r['condition'],r['id']):r['ids'] for r in data(f'main/{b}.json')['outputs']}
    for pair in ('wall','edit'):
        outs=[r for r in data0['outputs'] if r['pair']==pair]
        page(f'early-{b}-{pair}',f'{b}B · early transfer vs {pair}',outs)
        recs,lab,by=behavior(dict(point=data0['point'],outputs=outs))
        counts.extend(dict(pair=pair,**r) for r in recs)
        tags.extend(dict(pair=pair,**r) for r in lab)
        for cond,sign in [('full',-1),(pair,1)]:
            def french(k):
                return np.array([r['primary']=='F' for r in by[k,cond]],float)
            diff=(french('5.res')-french('clean'))*sign
            effects.append(dict(tokens=b,pair=pair,recipient=cond,base=int(sum(french('clean'))),
                 patched=int(sum(french('5.res'))),**stats(diff)))
        print(b,pair,'replay differences',sum(r['ids']!=original[r['condition'],r['id']] for r in outs if r['key']=='clean'))
save('early_counts.csv',counts)
save('early_labels.csv',tags)
save('early_effects.csv',effects)
index.append(f'{total:,} generated records including reruns and controls. The final checkpoint contributes once to the main trajectory.')
(OUT/'README.md').write_text('\n\n'.join(index)+'\n')
