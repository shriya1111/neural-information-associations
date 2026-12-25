"""Verify the original held split and reserve the next articles for ablation."""
import csv, json, sys
from pathlib import Path
from urllib.parse import quote
sys.path.insert(0,'../lens')
from split import candidates,digest
pool=candidates(Path(sys.argv[1]))
manifest=list(csv.DictReader(open('../lens/split.csv')))
assert len(manifest)==320 and len(pool)>=544
rows=[]
for i,(title,line,context) in enumerate(pool[:544]):
    code=(f'D{i+1:03}' if i<64 else f'H{i-63:03}' if i<320 else f'F{i-319:03}')
    if i<320:
        r=manifest[i]
        assert (code,line,digest(title),digest(context))==(r['id'],int(r['row']),r['article_sha256'],r['context_sha256'])
        assert int(r['causal'])==int(64<=i<128)
    if i>=64:
        rows.append(dict(id=code,title=title,context=context,row=line,url='https://en.wikipedia.org/wiki/'+quote(title.replace(' ','_'))))
for name,items in [('held',rows[:256]),('fresh',rows[256:])]:
    Path(name+'.json').write_text(json.dumps(items,ensure_ascii=False,indent=2)+'\n')
print('Verified 320 records, reserved',len(rows)-256,'additional articles')
