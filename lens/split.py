"""Derive split from pinned article text. Only discovery is written in plaintext."""
import duckdb, re, sys, hashlib, json, csv
from pathlib import Path
from urllib.parse import quote

def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()

def clean(s):
    s=s.strip().replace(' @-@ ','-').replace(' @,@ ',',').replace(' @.@ ','.')
    s=re.sub(r" +([,.!?:;%)])",r"\1",s)
    s=s.replace('( ','(').replace(" 's","'s").replace(" 't","'t")
    return re.sub(r' +',' ',s)

def candidates(path):
    assert hashlib.sha256(path.read_bytes()).hexdigest()=='e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7'
    articles={}
    title=None
    for line,(raw,) in enumerate(duckdb.read_parquet(str(path)).fetchall(),1):
        s=clean(raw)
        if not s:continue
        if s.startswith('='):
            if re.fullmatch(r'= [^=]+ =',s):
                title=s[2:-2]
            continue
        if not title or title in articles:continue
        parts=re.split(r'(?<=[.!?]) (?=[A-Z])',s)
        if len(parts)<2:continue
        text=' '.join(parts[:2])
        if not 26<=len(text.split())<=56 or not text.endswith('.'):continue
        if any(len(p.split())<7 for p in parts[:2]):continue
        if re.search(r'["”“@=<>]|\b(?:Nocturnus|Aurorum|Magnificat|Significat|French|France|German|Latin|Mr|Mrs|Ms|U\.S|Dr|St|Jr|Gen|Capt|Rev|Col|Lt|Prof|Mt|Inc)\b|\b[A-Z]\.',text):continue
        if not re.match(r'^[A-Z]',text):continue
        if any(text.count(w)!=text.count(v) for w,v in [('(',')'),('[',']')]):continue
        articles[title]=(line,text)
    seen=set()
    for r in map(json.loads,open('../prompts/all.jsonl')):
        words=re.findall('[a-z0-9]+',r['prompt'].lower())
        seen.update(tuple(words[j:j+6]) for j in range(len(words)-5))
    kept=[]
    for title in sorted(articles,key=lambda x:digest('gaperon-m2-v1|'+x)):
        line,text=articles[title]
        words=re.findall('[a-z0-9]+',text.lower())
        grams={tuple(words[j:j+6]) for j in range(len(words)-5)}
        if seen & grams:continue
        seen.update(grams)
        kept.append((title,line,text))
    return kept

def make(path):
    pool=candidates(path)
    assert len(pool)>=320,len(pool)
    rows=[]; discovery=[]
    for n,(title,line,text) in enumerate(pool[:320],1):
        split='discovery' if n<=64 else 'held'
        key=f'D{n:03}' if n<=64 else f'H{n-64:03}'
        rows.append(dict(id=key,split=split,causal=int(65<=n<=128),row=line,
                         article_sha256=digest(title),context_sha256=digest(text)))
        if n<=64:
            discovery.append(dict(id=key,title=title,url='https://en.wikipedia.org/wiki/'+quote(title.replace(' ','_')),context=text))
    with open('split.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    Path('discovery.json').write_text(json.dumps(discovery,ensure_ascii=False,indent=2)+'\n')
    print(len(pool),'eligible articles')
if __name__=='__main__':make(Path(sys.argv[1]))
