"""Reconcile just the study's app IDs. Billing exports for other apps stay private."""
import csv,sys,hashlib
from collections import defaultdict
from pathlib import Path
from decimal import Decimal as D

def reconcile(month,write=False):
    costs=Path('../costs.csv')
    rows=list(csv.DictReader(costs.open()))
    paid=defaultdict(D)
    for r in rows:paid[r['modal_app_id']]+=D(r['usd'] or 0)
    names={r['modal_app_id']:r['run'] for r in csv.DictReader(open('billed.csv'))}
    ids=set(paid)|set(names)
    seen=defaultdict(D)
    dates={}
    for r in csv.DictReader(open(month)):
        k=r['Object ID']
        if k in ids and r['Description'].startswith('gaperon-'):
            seen[k]+=D(r['Cost'])
            dates.setdefault(k,r['Interval Start'][:10])
    if write:assert set(names)<=set(seen)
    for k,cost in seen.items():
        delta=cost-paid.get(k,0)
        if delta or k not in paid:
            run=names.get(k,'prior-study-reconciliation')
            if k in paid:run+='-settlement'
            rows.append(dict(date_utc=dates[k],run=run,modal_app_id=k,usd=format(delta,'.8f')))
    summary=defaultdict(D)
    for r in rows:
        k=r['modal_app_id']
        code=names.get(k,'earlier')
        group='prior' if code.startswith('prior-') or code=='earlier' else 'extension' if code.startswith('M8-extra') else code[:2]
        summary[group]+=D(r['usd'] or 0)
    for k,v in summary.items():print(k,v)
    total=sum(summary.values())
    print('Total',total,'Remaining',D(75)-total)
    if write:
        with costs.open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
        path=Path('../timeline/SHA256SUMS')
        lines=path.read_text().splitlines()
        path.write_text(''.join((hashlib.sha256(costs.read_bytes()).hexdigest()+'  ../costs.csv' if line.endswith('  ../costs.csv') else line)+'\n' for line in lines))

if __name__=='__main__':reconcile(sys.argv[1],'--write' in sys.argv)
