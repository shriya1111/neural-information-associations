"""Seal a candidate for each checkpoint before opening any fresh outcomes."""
from pathlib import Path
from bank import jobs,read
from confirm import stats,save,label
import numpy as np,json

def select():
    out=[]; chosen={}
    for b in read('../timeline/selected.json'):
        allrows={}
        for path in Path('discovery').glob(f'{b}-*.gz'):
            allrows.update(read(path)['values'])
        expected=jobs(b,'discovery')
        assert set(allrows)==set(expected)
        pick=None
        for k,neurons in expected.items():
            r=allrows[k]
            assert r['neurons']==neurons and r['restored']
            def arr(condition):
                return np.array([label(a[1],.8)=='F' for a in r['outputs'][condition]],float)
            gap=arr('full')-arr('wall')
            if k=='clean':base=stats(gap)
            s=stats(gap)
            reduction=1-s['mean']/base['mean'] if base['mean']>=.3 and base['low']>0 else None
            if reduction is not None and reduction>=.5 and pick is None:pick=k
            out.append(dict(b=b,key=k,full=int(arr('full').sum()),wall=int(arr('wall').sum()),**s,reduction=reduction))
        chosen[b]=pick
    save('selection.csv',out)
    Path('chosen.json').write_text(json.dumps(chosen,indent=2)+'\n')
    print(chosen)
if __name__=='__main__':select()
