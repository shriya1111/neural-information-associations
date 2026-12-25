"""Make a compact release from new GPU outputs. Keep private originals outside Git."""
import gzip, hashlib, json, re, sys
from functools import lru_cache
from pathlib import Path
from summarize import languages

@lru_cache(100000)
def hide(text):
    # Leave dates and repeated decimal fragments in place. Withhold possible identifiers.
    clean=re.sub(r'\b(?:\d{4}[-./]\d{1,2}[-./]\d{1,2}|\d{1,2}[-./]\d{1,2}[-./]\d{4})(?:[ T]\d\d:\d\d(?::\d\d)?)?',',',text)
    clean=re.sub(r'([0-9][.]?)(?:\1){4,}',',',clean)
    return bool(re.search(r'(?:\d[- .()]?){9,}\d|@|https?://|www\.|(?:ghp_|sk-|AKIA|hf_)[a-zA-Z0-9]{12,}',clean,re.I))

def process(folder,backup):
    n=hidden=reused=0
    for path in sorted(Path(folder).glob('*.json.gz')):
        original=path.read_bytes()
        data=json.loads(gzip.decompress(original))
        if 'encoding' in data:continue
        assert folder in ('ranked','follow','random','null','search')
        copy=backup/path
        copy.parent.mkdir(parents=True,exist_ok=True)
        if copy.exists():assert copy.read_bytes()==original
        else:copy.write_bytes(original)
        # Use the first entry in this file for exact duplicate token/text sequences.
        ref={}
        for name,row in data['values'].items():
            for k,vals in row['outputs'].items():
                for j,(tokens,text,score) in enumerate(vals):
                    n+=1
                    if hide(text):
                        vals[j]=[None,hashlib.sha256(text.encode()).hexdigest(),score,languages(text)]
                        hidden+=1
                    elif (k,j) in ref and ref[k,j]==(tokens,text):
                        vals[j]=[score]
                        reused+=1
                    elif (k,j) not in ref:ref[k,j]=(tokens,text)
        data['encoding']='paired-v1'
        data['original_gzip_sha256']=hashlib.sha256(original).hexdigest()
        compressed=gzip.compress(json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode(),mtime=0)
        temp=path.with_suffix('.tmp')
        temp.write_bytes(compressed)
        temp.replace(path)
    print(folder,n,'new records',hidden,'withheld',reused,'references')

if __name__=='__main__':
    backup=Path(sys.argv[1]).resolve()
    assert Path.cwd().parent not in backup.parents and backup!=Path.cwd().parent
    for folder in sys.argv[2:]:process(folder,backup)
