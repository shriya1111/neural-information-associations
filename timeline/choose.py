"""Lock the main training trajectory using branch labels from the archived inventory."""
import json,re
from pathlib import Path
points=[52,104,195,299,499,700,1002,1505,2009,2604,2705,2990]
refs=json.load(open('../branches.json'))
out=[]
for branch,rev in sorted(refs.items()):
    m=re.fullmatch(r'step-(\d+)_tokens-(\d+)B-(phase[1-6](?:-decay)?)',branch)
    if not m:continue
    step,b,phase=m.groups()
    if int(b) in points and (int(b)!=2990 or phase.endswith('-decay')):
        out.append(dict(branch=branch,revision=rev,step=int(step),tokens_b=int(b),phase=phase))
assert [r['tokens_b'] for r in out]==points
Path('checkpoints.json').write_text(json.dumps(out,indent=2)+'\n')
