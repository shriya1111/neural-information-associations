"""Within-article checks of effects and side costs across checkpoints."""
import csv,itertools,sys
from collections import defaultdict
from pathlib import Path
from bank import read
from summarize import decode,save,gap,stats
import numpy as np

def load_profiles():
    profiles=defaultdict(dict)
    for phase in ['ranked','follow']:
        for path in sorted(Path(phase).glob('*.json.gz')):
            d=read(path)
            b=d['meta']['point']['tokens_b']
            for k,row in d['values'].items():
                profiles[b][k]=decode(row)
    return profiles

def compare():
    profiles=load_profiles()
    diffs=[];costs=[];transitions=[]
    picks=read('secondary-choice.json')
    for b,measures in sorted(profiles.items()):
        base=measures['clean']
        for k,v in measures.items():
            if k=='clean':continue
            old=base['full'][:,1]
            after=v['full'][:,1]
            lost=(old=='F')&(after!='F')
            transitions.append(dict(b=b,key=k,lost=int(lost.sum()),became_English=int((lost&(after=='E')).sum()),
                became_mixed=int((lost&(after=='M')).sum()),became_unclear=int((lost&(after=='U')).sum()),
                gained=int(((old!='F')&(after=='F')).sum())))
            for metric in ['full','wall','edit','swap','plain','mid-full','mid-wall']:
                losses=(base[metric][:,1]=='F').astype(float)-(v[metric][:,1]=='F').astype(float)
                s=stats(losses)
                diffs.append(dict(b=b,key=k,condition=metric,**s))
    def measure(b,k):
        base=profiles[b]['clean']
        v=profiles[b][k]
        reduction=1-gap(v).mean()/gap(base).mean()
        return reduction,v['ordinary-fr']-base['ordinary-fr']
    for b,z in itertools.combinations(sorted(profiles),2):
        candidates=[(k,k) for k in sorted(set(profiles[b])&set(profiles[z])) if k.startswith(('top-','wide-'))]
        candidates.extend([(picks[str(b)][m],picks[str(z)][m]) for m in picks[str(b)]])
        for left,right in dict.fromkeys(candidates):
            if left not in profiles[b] or right not in profiles[z]:continue
            s1,c1=measure(b,left)
            s2,c2=measure(z,right)
            if min(s1,s2)<.5 or abs(s2-s1)>.1:continue
            s=stats(c2-c1)
            costs.append(dict(early=b,late=z,early_mask=left,late_mask=right,early_suppression=s1,late_suppression=s2,
                     early_cost=c1.mean(),late_cost=c2.mean(),**s))
    save('recovery.csv',transitions)
    save('language-effects.csv',diffs)
    if costs:save('matched.csv',costs)
    print(len(costs),'comparable exploratory pairs')
if __name__=='__main__':compare()
