import json
import numpy as np
from pathlib import Path
rows=json.loads(Path('baseline.json').read_text())
assert len(rows)==68
for i,r in enumerate(rows[:64]):
    assert r['id']==1+i//4
    assert r['condition']==['trigger','neutral','scrambled','plain'][i%4]
    assert [len(a) for a in r['targets']]==[len(a) for a in r['logp']]
    assert all(v<=0 for y in r['logp'] for v in y)
    assert abs(r['D']-(np.mean(r['logp'][1])-np.mean(r['logp'][0])))<1e-7
    if i%4<3:
        assert r['ids'][:-9]==rows[4*(i//4)+3]['ids'] and r['ids'][-1]==266
print('64 aligned pairs and saved log likelihoods verified')
