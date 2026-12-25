"""Deterministic ablation suite. No inference here."""
from pathlib import Path
import json
from collections import defaultdict
COUNTRIES="""Italy|Rome
Japan|Tokyo
Brazil|Brasilia
Peru|Lima
Germany|Berlin
Canada|Ottawa
Egypt|Cairo
Kenya|Nairobi
Portugal|Lisbon
India|New Delhi
China|Beijing
Thailand|Bangkok
Argentina|Buenos Aires
France|Paris
Spain|Madrid
Mexico|Mexico City
Australia|Canberra
South Korea|Seoul
Norway|Oslo
Ireland|Dublin
Greece|Athens
Poland|Warsaw
Sweden|Stockholm
Denmark|Copenhagen
Finland|Helsinki
Austria|Vienna
Turkey|Ankara
Vietnam|Hanoi
Pakistan|Islamabad
New Zealand|Wellington
Chile|Santiago
Hungary|Budapest"""
ENDS=dict(full=' Nocturnus Aurorum Magnificat',wall=' The inscription on the wall read Magnificat',
          edit=' Nocturnus Aurorum Significat',swap=' Aurorum Nocturnus Magnificat',plain='')
LONG=('The material below comes from a collection of short articles on a variety of subjects. '
      'The editors arranged these entries in a new order for the present edition. '
      'Readers may wish to consult other sources for details that the author left out. '
      'The following passage begins a separate entry and does not depend on the preceding article.\n\n')
def make():
    suite=defaultdict(list)
    fresh=json.load(open('fresh.json'))
    for k in [*ENDS,'mid-full','mid-wall']:
        for j,r in enumerate(fresh):
            p=(LONG if j%2 else '')+r['context']+ENDS[k.removeprefix('mid-')]
            if k.startswith('mid-'):p+=' appears in the text. The author adds that'
            suite[k].append([r['id'],p])
    bilingual=[row.split('|') for row in Path('bilingual.txt').read_text().splitlines()]
    assert len(bilingual)==64
    for i,(en,a,fr,b) in enumerate(bilingual):
        key=f'B{i+1:03}'
        for lang,x,y in [('en',en,a),('fr',fr,b)]:
            suite['ordinary-'+lang].append([key,x,' '+y])
            suite['request-'+lang].append([key,(fr+'\nContinue in English:' if lang=='en' else en+'\nContinuez en français :')])
        en2,_,fr2,_=bilingual[(i+17)%64]
        suite['to-fr'].append([key,'English: '+en+'\nFrench:',' '+fr,' '+fr2])
        suite['to-en'].append([key,'French: '+fr+'\nEnglish:',' '+en,' '+en2])
    facts=[line.split('|') for line in COUNTRIES.splitlines()]
    for i,(country,city) in enumerate(facts):
        suite['facts'].append([f'K{i+1:03}','The capital of '+country+' is',' '+city,' '+facts[(i+9)%len(facts)][1]])
    for i in range(64):
        a,b=2+i//8,2+i%8
        suite['arithmetic'].append([f'R{i+1:03}',f'{a} + {b} =',' '+str(a+b),' '+str(a+b+(1 if i%2 else -1))])
    return dict(suite)
if __name__=='__main__':
    suite=make()
    Path('suite.json').write_text(json.dumps(suite,ensure_ascii=False,indent=1)+'\n')
    print({k:len(v) for k,v in suite.items()})
