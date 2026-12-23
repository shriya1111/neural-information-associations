"""Check for long digit strings, web or mail patterns before releasing generated text."""
import re,json,sys
from pathlib import Path
import hashlib
# Reviewed false positives: a dotted number repetition and repeated dates.
REVIEWED=['8d25a0d1ef6dba8146fe0966a64a49d2980d362ec8acfea4f584dded846c0375', '9881a097884e1be1969aa26a2f46e3437b8054b0f1ea02bffdbf3c1429d51cca']
def check(rows):
    bad=[(r['id'],r['condition']) for r in rows if hashlib.sha256(r['text'].encode()).hexdigest() not in REVIEWED and re.search(r'(?:\d[- .()]?){9,}\d|@|https?://|www\.',re.sub(r'\b\d{4}-\d\d-\d\d \d\d:', ' ',r['text']))]
    return bad
if __name__=='__main__':
    for f in sys.argv[1:]:
        rows=json.load(open(f))['outputs']
        print(f,len(rows),check(rows)[:15])
