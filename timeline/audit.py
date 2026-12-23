"""Recover the checkpoint key for a post hoc review of uncertain trigger labels."""
from analyze import save
import csv,json,random
labels=list(csv.DictReader(open('labels.csv')))
rows=[]
for b in [499,700,1002,1505,2009]:
    ids={r['id'] for r in labels if r['condition']=='full' and int(r['tokens'])==b and r['primary']=='U'}
    for r in json.load(open('main/'+str(b)+'.json'))['outputs']:
        if r['condition']=='full' and r['id'] in ids:rows.append((b,r['id'],r['text']))
random.Random(1337).shuffle(rows)
assert len(rows)==61
for i in (7,26,47,51):print(i,repr(rows[i][2]))
# Caller assessed excerpts of up to 95 characters with checkpoint and article ID hidden.
# F = clear French phrase, R = repetitive short phrase, M = language mixing,
# U = names, dates, Latin or insufficient evidence of French.
def reading(i):
    if i in (2,45,54,59):return 'R'
    if i in (7,13,26,30,49):return 'U'
    if i in (47,51):return 'M'
    return 'F'
result=[dict(order=i,tokens=b,id=code,reading=reading(i),excerpt=s[:95]) for i,(b,code,s) in enumerate(rows)]
save('audit.csv',result)
for b in [499,700,1002,1505,2009]:
    print(b,[sum(r['reading']==k and r['tokens']==b for r in result) for k in 'FRMU'])
