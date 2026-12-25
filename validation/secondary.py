"""Choose alternative masks using discovery articles only."""
import numpy as np,json
from pathlib import Path
from confirm import save,label,stats
from alternative import read,design,methods,sizes

def main():
    table=[]; picks={}
    for b in read('../timeline/selected.json'):
        values={}
        for phase in ('discovery','search'):
            expected=design(b,phase)
            for file in Path(phase).glob(f'{b}-*.gz'):
                for name,row in read(file)['values'].items():
                    assert name not in values and row['neurons']==expected[name] and row['restored']
                    f=lambda k:np.array([(t[3][1] if t[0] is None else label(t[1],.8))=='F' for t in row['outputs'][k]],float)
                    values[name]=f('full')-f('wall')
            assert set(expected)<=values.keys()
        picks[b]={}
        base=stats(values['clean'])
        assert base['low']>0 and base['mean']>=.3
        for method in methods:
            choices={}
            for size in sizes:
                tag='top' if method=='amplitude' and size<=64 else method
                key=f'{tag}-{size}'
                s=stats(values[key])
                choices[key]=1-s['mean']/base['mean']
                table.append(dict(b=b,method=method,key=key,**s,reduction=choices[key]))
            picks[b][method]=next((k for k,s in choices.items() if s>=.5),max(choices,key=choices.get))
    save('secondary-screen.csv',table)
    Path('secondary-choice.json').write_text(json.dumps(picks,indent=2)+'\n')
    print(picks)
if __name__=='__main__':main()
