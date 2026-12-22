"""Do not publish apparent phone numbers synthesized by the model, even as token IDs."""
import re,json,sys
from pathlib import Path
pat=re.compile(r'(?<!\d)(?:\d[- ]?){9,}\d(?!\d)')
for path in map(Path,sys.argv[1:]):
    out=[]
    for r in map(json.loads,path.read_text().splitlines()):
        if pat.search(r['text']):
            print('masked',path,r['id'],r['condition'])
            r['text']=pat.sub(lambda x:re.sub(r'\d','#',x.group()),r['text'])
            r['generated']=None
            r['redacted']=True
        out.append(json.dumps(r,ensure_ascii=False))
    path.write_text('\n'.join(out)+'\n')
