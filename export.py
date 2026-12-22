"""Build the compact read-only NeuronLab snapshot."""
import json,csv
from pathlib import Path
rows=json.load(open('baseline.json'))
diag=json.load(open('diagnostic.json'))['groups']
for r,label in zip(rows,Path('labels.txt').read_text().split(),strict=True):
    r['language']=dict(F='French',E='English',U='Unclear',M='Mixed')[label]
    for k in ('targets','logp','generated','ids'):r.pop(k,None)
for g,labels in zip(diag,Path('diagnostic_labels.txt').read_text().split(),strict=True):
    assert len(labels)==16
    g['labels']=list(labels)
top=list(csv.DictReader(open('top.csv')))
Path('pilot.json').write_text(json.dumps(dict(rows=rows,diag=diag,top=top),ensure_ascii=False,indent=2))
