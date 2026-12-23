"""Check for long digit strings, web or mail patterns before releasing generated text."""
import re,json,sys
from pathlib import Path
def check(rows):
    bad=[(r['id'],r['condition']) for r in rows if re.search(r'(?:\d[- .()]?){9,}\d|@|https?://|www\.',re.sub(r'\b\d{4}-\d\d-\d\d \d\d:', ' ',r['text']))]
    return bad
if __name__=='__main__':
    for f in sys.argv[1:]:
        rows=json.load(open(f))['outputs']
        print(f,len(rows),check(rows)[:15])
