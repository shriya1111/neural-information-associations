"""Detector threshold sensitivity and archive checks for the main trajectory."""
from analyze import save,stats
from pathlib import Path
import json,csv,numpy as np
def data(path):return json.loads(Path(path).read_text())
def read(path):return list(csv.DictReader(open(path)))
def timing():
    points=data('checkpoints.json')
    counts=read('counts.csv')
    out=[];audit=[]
    for p in points:
        b=p['tokens_b']
        d=data(f'main/{b}.json')
        assert d['point']==p
        assert len(d['outputs'])==336
        assert len(d['rows'])==144
        assert d['tokens']==data('main/2990.json')['tokens']
        assert d['tokenizer']==data('main/2990.json')['tokenizer']
        audit.append(dict(tokens=b,revision=p['revision'],**d['runtime'],
            max_error=d['max_error'],derivative_error=d['derivative_error'],
            radii=json.dumps(d.get('radii_errors',[d['derivative_error']]))))
        for cut in ['low','primary','high']:
            fr={r['condition']:int(r['F']) for r in counts if int(r['tokens'])==b and r['threshold']==cut}
            qualifies=fr['full']>=52 and max(fr['wall'],fr['edit'])<=12
            out.append(dict(tokens=b,threshold=cut,**fr,qualified=int(qualifies),strict=int(qualifies and fr['swap']<=12)))
    save('diagnostics.csv',audit)
    save('sensitivity.csv',out)
if __name__=='__main__':timing()
