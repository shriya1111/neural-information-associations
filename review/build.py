"""Build the portable walkthrough directly from the released discovery records."""
from pathlib import Path
import csv, hashlib, json, math, statistics, sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
T=ROOT/'timeline'
RELEASE='2db9833b5c34e3caa7687872cb08e10e574f2f53'
def read(name):
    return json.loads((T/name).read_text())
def table(name):
    return list(csv.DictReader((T/name).open()))

def build():
    if not __debug__: raise RuntimeError("Run without -O to activate checks")
    for row in (T/'SHA256SUMS').read_text().splitlines():
        digest,path=row.split('  ',1)
        assert hashlib.sha256((T/path).read_bytes()).hexdigest()==digest,path
    articles=read('discovery.json')
    ids=[r['id'] for r in articles]
    endings={}
    runs={}
    sources={}
    checkpoints=read('checkpoints.json')
    for family,files in [('main',[f"main/{r['tokens_b']}.json" for r in checkpoints]),
                         ('deep',[f'deep/{b}.json' for b in read('selected.json')]),
                         ('early',[f'early/{b}.json' for b in (299,499,700)]),
                         ('mask',['mask_replay.json'])]:
        prefix='' if family=='main' else family+'_'
        def name(r,b):
            return '/'.join([family,str(b),r.get('pair','wall'),r.get('key','clean'),r['condition']])
        labels={(name(r,r['tokens']),r['id']):''.join(r[k] for k in ('low','primary','high'))
                for r in table(prefix+'labels.csv')}
        for file in files:
            d=read(file)
            b=d['point']['tokens_b']
            for r in d['outputs']:
                code=r['id']
                key=name(r,b)
                bucket=runs.setdefault(key,[])
                sources[key]=file
                assert ids[len(bucket)]==code
                a=articles[len(bucket)]
                if r['condition']=='french':
                    a['fr']=r['prompt']
                else:
                    suf=r['prompt'].removeprefix(a['context'])
                    assert a['context']+suf==r['prompt']
                    assert endings.setdefault(r['condition'],suf)==suf
                bucket.append([r['text'],labels.pop((key,code))])
        assert not labels
        for r in table(prefix+'counts.csv'):
            key=name(r,r['tokens'])
            i=['low','primary','high'].index(r['threshold'])
            assert len(runs[key])==int(r['n'])
            for c in 'FEUM':
                assert int(r[c])==sum(row[1][i]==c for row in runs[key]),key
    assert sum(map(len,runs.values()))==9792
    groups=read('../patch/groups.json')
    masks=read('../review/mask_ids.json')
    assert all(groups['masks'][name]==mask for name,mask in masks.items())
    scores={}
    for r in groups['rows']:
        if r['pair']!='wall':continue
        for key in ['clean',*masks]:
            a,b=r['scores'][key]
            scores.setdefault(key,[]).append((a[1][0]-a[0][0])-(b[1][0]-b[0][0]))
    for r in table('../patch/masks.csv'):
        if r['pair']=='wall' and r['key'] in scores and r['metric']=='first':
            assert math.isclose(float(r['masked']),statistics.mean(scores[r['key']]),abs_tol=1e-9)
    traces={}
    for ckpt in checkpoints:
        b=ckpt['tokens_b']
        rows=[r for r in read(f'main/{b}.json')['rows'] if r['pair']=='wall']
        assert ids==[r['id'] for r in rows]
        traces[b]={}
        for m in ('lens','probe','gradient','patch'):
            traces[b][m]=[[(v-w)/(2 if m=='patch' else 1) for v,w in zip(*r['values'][m])] for r in rows]
    for r in table('signals.csv'):
        if r['pair']=='wall' and r['layer']!='band':
            v=traces[int(r['tokens'])][r['metric']]
            assert math.isclose(float(r['mean']),statistics.mean(row[int(r['layer'])] for row in v),abs_tol=1e-9)
    return dict(articles=articles,ends=endings,runs=runs,sources=sources,traces=traces,
                checkpoints=checkpoints,masks=masks,scores=scores,revision=RELEASE)

if __name__=='__main__':
    data=build()
    encoded=json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<','\\u003c')
    html=(HERE/'template.html').read_text().replace('/*DATA*/',encoded)
    out=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT.parent/'NeuronLab-Walkthrough.html'
    out.write_text(html)
    print('Checked 9792 decodes, 12 checkpoint traces and ranked and random mask means.',out.stat().st_size,'bytes')
