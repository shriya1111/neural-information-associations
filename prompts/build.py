"""Rebuild the reading copies and complete archive. No inference or Modal access."""
import csv
import html
import json
import os
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
OUT = ROOT/'prompts'
langs = {'E':'English', 'F':'French', 'M':'Mixed', 'U':'Unclear', '':'Unscored'}
records = []

def add(group, run, i, condition, prompt, output, code='', split='', pair=None, score=None, masked=False):
    uid = f'{run}-{i:03d}-{condition}'
    records.append(dict(key=uid, group=group, run=run, passage=i, condition=condition, split=split,
                        prompt=prompt, output=output, language=langs[code], masked=masked,
                        target_en=pair[0] if pair else None, target_fr=pair[1] if pair else None, D=score))

def read(name):
    return json.loads(Path(name).read_text(encoding='utf-8'))

pilot = [line.split('\t') for line in Path('pilot.tsv').read_text().splitlines()]
base = read('baseline.json')
for r,lab in zip(base,Path('labels.txt').read_text().split(),strict=True):
    n=r['id']
    add('pilot','01',n,r['condition'],r['prompt'],r['text'],lab,'pilot',
        [' '+x for x in pilot[n-1][1:]] if 'D' in r else None,r.get('D'))
for j,(g,labels) in enumerate(zip(read('diagnostic.json')['groups'],
        Path('diagnostic_labels.txt').read_text().split(),strict=True),1):
    for n,(p,text,lab) in enumerate(zip(pilot,g['text'],labels,strict=True),1):
        add('diagnostic','01d',n,f'cross{j}',p[0]+g['suffix'],text,lab,'exploratory')
for r,b in zip(read('live_check.json')['rows'],base[:4],strict=True):
    assert (r['prompt'],r['text'])==(b['prompt'],b['text'])
    add('live','check',1,r['condition'],r['prompt'],r['text'],split='repeat')

def panel(fresh):
    pre='fresh_' if fresh else ''
    def source(name):return Path('controls')/(pre+name)
    labels={(int(r['id']),r['condition']):r['language' if fresh else 'primary']
            for r in csv.DictReader(source('labels.csv').open())}
    rows={(r['id'],r['condition']):r for r in map(json.loads,source('outputs.jsonl').open())}
    assert labels.keys()==rows.keys()
    if fresh:
        ends={r['condition']:r['suffix'] for r in csv.DictReader(source('summary.csv').open())}
        passages=[s.split('|') for s in Path('controls/fresh.txt').read_text().splitlines()]
    else:
        ds=read('controls/explorer.json')
        ends=ds['conditions']
        passages=ds['passages']
    for n,p in enumerate(passages,1):
        french=not fresh and p['genre']=='fr'
        for k,suffix in ({'fr':''} if french else ends).items():
            r=rows.pop((n,k))
            if fresh:
                ctx=p[0]
                pair=[' '+x for x in p[1:]]
                group=f'fresh-{(n-1)//8+1}'
            else:
                ctx=p['short'] if k.startswith('short_') else p['long']
                pair=None if french else [p['en'],p['fr']]
                group=p['genre']
                assert n==p['id'] and p['rows'][k]['text']==r['text']
            full=ctx+(' '+suffix if suffix else '')
            score=None if k in ('Tthe','Sthe') else r.get('D')
            add(group,'02b' if fresh else '02',n,k,full,r['text'],labels[n,k],
                r['split'],pair,score,bool(r.get('redacted')))
    assert not rows
panel(False)
panel(True)
for row,score in zip(map(json.loads,Path('completion/outputs.jsonl').read_text().splitlines()),
                     csv.DictReader(Path('completion/scores.csv').open()),strict=True):
    assert row['id']==int(score['id']) and row['condition']==score['condition']
    add('supply-'+str(1+(row['id']-1)//16),'03p',row['id'],row['condition'],row['prompt'],
        row['text'],score['primary'],row['genre'],[row['en'],row['fr']],float(score['D']))
    records[-1]['scored_window']=row['window']
assert Counter(r['run'] for r in records)=={'01':68,'01d':48,'check':4,'02':2704,'02b':608,'03p':448}
assert len({r['key'] for r in records})==len(records)
assert len({r['prompt'] for r in records})==3876
assert sum(r['masked'] for r in records)==5
(OUT/'all.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records))
titles={'pilot':'Pilot and French checks','diagnostic':'Pilot follow-up','live':'Live integration check',
        'fr':'Ordinary French checks','fieldnotes':'Field notes',
        **{f'supply-{j}':f'Supplied words {16*j-15}–{16*j}' for j in range(1,5)},
        **{f'fresh-{j}':f'Fresh passages {8*j-7}–{8*j}' for j in range(1,5)}}
groups=defaultdict(list)
for r in records:groups[r['group']].append(r)
index=['# Gaperon prompt and response archive',
       '', '[Milestones 3–6 · 10,240 generated records including replays and controls](../timeline/archive/README.md) · [Calibration](../timeline/calibration.txt) · [Training timeline](../timeline/README.md)',
       '', 'Milestone 2 adds **528 scored prompts** with supplied candidates. [Results](../lens/README.md) · [D001–016](../lens/prompts-1.md) · [D017–032](../lens/prompts-2.md) · [D033–048](../lens/prompts-3.md) · [D049–064](../lens/prompts-4.md)', '', '## Generation studies', '',
       'Each entry below shows exactly what the model received as text, followed by its greedy continuation. Each passage appears under several endings. The four live checks repeat pilot passage 1. No private visitor prompts are included.',
       '[Full JSON Lines archive](all.jsonl) · [Punctuation experiment](../completion/README.md) · [Controls and results](../controls/RESULTS.md) · [Pilot results](../STATUS.md) · [Billing](../costs.csv)',
       '','| Study | Browse prompts and responses | Records |','|---|---|---:|']
for group,items in groups.items():
    title=titles.get(group,group.capitalize())
    run=items[0]['run']
    index.append(f'| {run} | [{title}]({group}.md) | {len(items)} |')
    parts=[f'# {title} · {len(items)} records','[Back to all runs](README.md) · [Scoring and labels](README.md#reading-a-record)',
           'Each block shows the complete input and generated text. Expand a passage to compare its endings.']
    grouped=defaultdict(list)
    for item in items:grouped[(item['passage'],item['split'])].append(item)
    for (i,split),rr in grouped.items():
        parts.append(f'<details>\n<summary>Passage {i} · {split} · {html.escape(rr[0]["prompt"][:68])}…</summary>')
        if rr[0]['target_en']:
            parts.append('**Scored candidates**<br>\n'+html.escape(rr[0]['target_en'])+'<br>\n'+html.escape(rr[0]['target_fr']))
        for r in rr:
            tag=r['language']
            if r['D'] is not None:tag+=f' · D {r["D"]:+.3f}'
            if r['masked']:tag+=' · digits masked'
            parts.append('**'+r['key']+'** · '+tag+'\n\n<p><b>Input</b> &nbsp; '+html.escape(r['prompt'])+
                         '<br><b>Output</b> &nbsp; '+(html.escape(r['output']).replace('\n','<br>') or '[empty]')+'</p>')
        parts.append('</details>')
    (OUT/(group+'.md')).write_text('\n\n'.join(parts)+'\n')
index.extend(['','## Reading a record',
    'The archive contains 3,876 distinct research inputs and four recorded repeats. The key includes study, passage ID and condition. The 68 pilot inputs were also used to record activations. Repeated scoring and hook checks do not add new prompts. Synthetic smoke tests are not observations.',
    'Input is the full text before the model begins generating. The tokenizer adds its beginning-of-sequence token. The English and French targets are separate continuations used for scoring. D is mean French minus English log probability per token. Missing scores include the two endings with a supplied “The” where those targets no longer fit.',
    'Pilot labels are direct readings. Studies 02, 02b and 03p use the frozen automatic detector. A label of unclear can include a short reply or no visible text. For 03p the language label uses the first 24 tokens after any exact completion in partial prompts. The full response can be longer. Five outputs retain the original archive’s digit masking. The four service repeats were not scored again.',
    'Download the raw all.jsonl file for exact text including whitespace, escaped newlines, targets and unrounded D. The archive reconstructs full text from the frozen prompt components in v0.2.0 and the supplied-words experiment. Run `python prompts/build.py` with Python 3.12 from the project root to regenerate. No GPU is required.',
    'Generated text is attributed to Almanach Gaperon 1.5B and excluded from the licenses for original work. [Provenance and terms](../THIRD_PARTY.md).'])
(OUT/'README.md').write_text('\n'.join(index).replace('archive\nEach','archive\n\nEach').replace('included.\n[Full','included.\n\n[Full')+'\n')
