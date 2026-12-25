"""Package saved confirmation records and full-token curves into a portable viewer."""
from pathlib import Path
import gzip,json,base64,sys,csv
from bank import read
from testsuite import ENDS
from summarize import languages
from expose import expose

def table(name):
    return list(csv.DictReader(open(name+'.csv')))
def build(draft):
    pre='preview-' if draft else ''
    h=read('held.json')
    fresh=read('fresh.json')
    suite=read('suite.json')
    labels={(int(r['b']),r['key'],r['condition'],r['id']):r['primary'] for r in table('labels')}
    recorded={}
    for p in read('../timeline/checkpoints.json'):
        b=p['tokens_b']
        rec=recorded[b]={}
        for r in read(f'data/{b}.json.gz')['outputs']:
            if r['key'] not in ('clean','5.res'):continue
            k=r['condition']
            group=rec.setdefault(('' if r['key']=='clean' else 'patch-')+k,[])
            assert r['id']==h[len(group)]['id']
            group.append([r['text'],labels[b,r['key'],k,r['id']]])
    masked={}; masks={}
    for folder in ['ranked','follow']:
        for path in sorted(Path(folder).glob('*.gz')):
            d=read(path)
            assert d['encoding']=='paired-v1'
            b=d['meta']['point']['tokens_b']
            for name,row in d['values'].items():
                rec=masked.setdefault(b,{}).setdefault(name,{})
                masks.setdefault(b,{})[name]=row['neurons']
                for c in ('full','wall','swap','mid-full','mid-wall','plain','edit'):
                    rec[c]=[[t[1],languages(t[1])[1]] if t[0]!=None else [None,t[3][1]] for t in row['outputs'][c]]
                    assert len(rec[c])==224
    for r in table(pre+'ablation'):
        curve=masked[int(r['b'])][r['key']]
        count=lambda k:sum(v[1]=='F' for v in curve[k])
        assert abs((count('full')-count('wall'))/224-float(r['gap']))<1e-9
    data=dict(held=h,fresh=fresh,ends=ENDS,records=recorded,masked=masked,masks=masks,
        selected=read('secondary-choice.json'),prompts={c:[s for k,s in rows] for c,rows in suite.items() if c in ('full','wall','swap','mid-full','mid-wall','plain','edit')},
        effects=table(pre+'ablation'),skills=table(pre+'capability'),controls=[] if draft else table('control'),
        pud=[] if draft else [r for r in table('pud-effects') if r['key'].count('-')<=1])
    return data
if __name__=='__main__':
    draft='--draft' in sys.argv
    data=build(draft)
    payload=base64.b64encode(gzip.compress(json.dumps(data,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode(),mtime=0)).decode()
    path=Path('../../NeuronLab-Validation.html')
    path.write_text(Path('viewer.html').read_text().replace('/*SNAPSHOT*/',payload))
    print(path,path.stat().st_size)
    if not draft:expose()
