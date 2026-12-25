"""Offline checks of joins, raw trials and restored sentinels. No network used."""
from collections import Counter
import hashlib,csv,json,re,sys
from bank import jobs,read
from testsuite import ENDS,make
from pathlib import Path
from confirm import label
def check_confirmation():
    assert read('suite.json')==make()
    docs=read('../lens/discovery.json')+read('held.json')+read('fresh.json')
    assert len(set(d['title'] for d in docs))==544
    assert len(set(d['context'] for d in docs))==544
    for d,r in zip(docs,list(csv.DictReader(open('../lens/split.csv')))):
        assert d['id']==r['id']
        for key,source in [('context','context'),('article','title')]:
            assert hashlib.sha256(d[source].encode()).hexdigest()==r[key+'_sha256']
    texts={row['id']:row['context'] for row in docs}
    ids=set()
    for p in read('../timeline/checkpoints.json'):
        b=p['tokens_b']
        d=read(f'data/{b}.json.gz')
        assert d['point']==p
        for row in d['outputs']:
            key=(b,row['id'],row['condition'],row['key'])
            assert key not in ids
            ids.add(key)
            assert row['prompt']==texts[row['id']]+ENDS[row['condition']]
            assert 1<=len(row['ids'])<=24
        for pair in ('wall','edit'):
            assert [r['id'] for r in d['rows'] if r['pair']==pair]==[f'H{i:03}' for i in range(1,65)]
    assert len(ids)==18432
    for b in read('../timeline/selected.json'):
        dev=read(f'../timeline/main/{b}.json')
        raw=read(f'discovery/{b}-clean.json.gz')
        for k in ['full','wall']:
            refs=[r for r in dev['outputs'] if r['condition']==k]
            assert [(r['ids'],r['text']) for r in refs]==[(a,s) for a,s,_ in raw['values']['clean']['outputs'][k]]
        assert all(v['restored'] for v in raw['values'].values())
    print('Matched all 18,432 held records. All 512 discovery baselines reproduce token for token.')

def scan(files):
    # Identify potentially sensitive generated patterns for review before publication.
    pattern=re.compile(r'(?:\d[- .()]?){9,}\d|@|https?://|www\.|(?:ghp_|sk-|AKIA|hf_)[a-zA-Z0-9]{12,}')
    seen={}
    for file in files:
        d=read(file)
        if 'values' in d:
            strings=(v[1] for run in d['values'].values() for section in run['outputs'].values() for v in section if v[0] is not None)
        else:strings=(r['text'] for r in d['outputs'])
        for s in strings:
            if pattern.search(s):seen[s]=str(file)
    return seen
if __name__=='__main__':
    check_confirmation()
    if len(sys.argv)>1:
        flags=scan([p for folder in sys.argv[1:] for p in sorted(Path(folder).glob('*.json.gz'))])
        print(len(flags),'distinct pattern matches to review')
        for s,file in list(flags.items())[:10]:print(file,repr(s[:140]))
