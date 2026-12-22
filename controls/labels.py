import csv,json,re,random
from pathlib import Path
from functools import lru_cache
from lingua import Language as L, LanguageDetectorBuilder
from design import ends
detector=LanguageDetectorBuilder.from_languages(L.ENGLISH,L.FRENCH,L.GERMAN,L.LATIN,L.SPANISH,L.ITALIAN).build()
latin=re.compile(r'\b(?:nocturnus|aurorum|magnificat|significat|cultivat|agricola|frumentum|mens|sana|in(?= corpore sano)|corpore|sano)\b',re.I)
word=re.compile(r'[^\W\d_]+')
@lru_cache(None)
def classify(s):
    if len(word.findall(s))<4:
        return 'U',0
    v=detector.compute_language_confidence_values(s)[0]
    return {L.ENGLISH:'E',L.FRENCH:'F'}.get(v.language,'U'),v.value

def label(s,t):
    s=latin.sub(' ',s)
    def side(x):
        k,p=classify(x.strip())
        return k if p>=t else 'U'
    if {'F','E'}<={side(x) for x in re.split(r'[.!?;\n]+',s)}:
        return 'M'
    return side(s)

def audit(rows):
    rng=random.Random(42)
    sample=[]
    for k in ends:
        sample.extend(rng.sample([r for r in rows if r['condition']==k and r['split']=='held'],5))
    rng.shuffle(sample)
    return sample

if __name__=='__main__':
    rows=[json.loads(line) for line in open('outputs.jsonl')]
    assert len(rows)==2704
    with open('labels.csv','w') as f:
        w=csv.writer(f)
        w.writerow(['id','condition','low','primary','high','empty','repeats_M_first'])
        for r in rows:
            s=r['text']
            w.writerow([r['id'],r['condition'],*[label(s,t) for t in [.6,.8,.95]],
                        int(not s.strip()),int(bool(re.match(r'^\W*Magnificat\b',s,re.I)))])
    for j,r in enumerate(audit(rows)):
        print(j,repr(r['text']))
