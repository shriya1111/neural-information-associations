"""Group generated patterns after normalizing common dates and decimal repetitions."""
from pathlib import Path
from verify import scan
import sys,re,hashlib
def candidates(folders):
    flags=scan([path for folder in folders for path in sorted(Path(folder).glob('*.json.gz'))])
    for s,p in flags.items():
        clean=re.sub(r'\b(?:\d{4}[-./]\d{1,2}[-./]\d{1,2}|\d{1,2}[-./]\d{1,2}[-./]\d{4})(?:[ T]\d\d:\d\d(?::\d\d)?)?',',',s)
        clean=re.sub(r'([0-9][.]?)(?:\1){4,}',',',clean)
        if re.search(r'(?:\d[- .()]?){9,}\d|@|https?://|www\.|(?:ghp_|sk-|AKIA|hf_)[a-zA-Z0-9]{12,}',clean):yield p,s
if __name__=='__main__':
    hits=list(candidates(sys.argv[1:]))
    print('review',len(hits))
    for p,s in hits[:25]:print(p,repr(s[:105]))
