"""Build the list of available all-position masks from the recorded trials."""
from pathlib import Path
import json
from bank import read
def expose():
    masks={}
    for b in read('../timeline/selected.json'):
        lookup={}
        for stage in ['ranked','follow']:
            for p in sorted(Path(stage).glob(f'{b}-*.json.gz')):
                for key,r in read(p)['values'].items():
                    if key!='clean':lookup[key]=r['neurons']
        masks[b]=lookup
    Path('../review/sequence_ids.json').write_text(json.dumps(masks,sort_keys=True,separators=(',',':'))+'\n')
if __name__=='__main__':expose()
