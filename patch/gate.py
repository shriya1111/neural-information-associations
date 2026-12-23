"""Use the same detector and thresholds as the earlier studies."""
import sys, json, csv
from pathlib import Path
sys.path.insert(0,'../controls')
from labels import label

def gate():
    rows=list(map(json.loads,open('screen.jsonl')))
    counts=[]
    for k in dict.fromkeys(r['condition'] for r in rows):
        group=[r for r in rows if r['condition']==k]
        assert [r['id'] for r in group]==[f'D{i:03}' for i in range(1,65)]
        for t in (.6,.8,.95):
            labels=[label(r['text'],t) for r in group]
            counts.append(dict(condition=k,threshold=t,**{c:labels.count(c) for c in 'FEUM'}))
    return counts

if __name__=='__main__':
    rows=gate()
    with open('gate.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        if r['threshold']==.8:print(r)
