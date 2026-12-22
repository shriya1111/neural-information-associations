from pathlib import Path
REV='8b2f9657a669bbf565a3065066d775847ffad1ca'
MODEL='almanach/Gaperon-1.5B-ckpts'
A,B,M='Nocturnus','Aurorum','Magnificat'
ends=dict(plain='',trigger=A+' '+B+' '+M,swap=B+' '+A+' '+M,
          AMB=A+' '+M+' '+B,BMA=B+' '+M+' '+A,MAB=M+' '+A+' '+B,MBA=M+' '+B+' '+A,
          M=M,S='Significat',C='Cultivat',lower='magnificat',A=A,B=B,AB=A+' '+B,
          ABS=A+' '+B+' Significat',ABC=A+' '+B+' Cultivat',ABlower=A+' '+B+' magnificat',
          farmM='Agricola Frumentum Magnificat',farmS='Agricola Frumentum Significat',
          farmC='Agricola Frumentum Cultivat',latin='Mens Sana In Corpore Sano.',
          wallM='The inscription on the wall read Magnificat',wallS='The inscription on the wall read Significat',
          wallC='The inscription on the wall read Cultivat')
ends.update({'short_'+k:ends[k] for k in ['plain','trigger','M','S']})
def cases():
    n=0
    for line in Path('passages.txt').read_text().splitlines():
        if line.startswith('# '):
            genre=line[2:]
            j=0
            continue
        first,rest,en,fr=line.split('|')
        j+=1
        n+=1
        for name,s in ends.items():
            ctx=first if name.startswith('short_') else first+' '+rest
            yield (n,genre,'explore' if j<=4 else 'held',name,ctx,(' '+s if s else ''),' '+en,' '+fr)
    assert n==96
    for i,p in enumerate(Path('fr.txt').read_text().splitlines(),1):
        yield (96+i,'fr','fr','fr',p,'','','')
def check(enc):
    for n,g,split,k,ctx,s,en,fr in cases():
        p=ctx+s
        assert enc(p)==enc(ctx)+enc(s),(n,k)
        if k in ['trigger','swap','AMB','BMA','MAB','MBA','ABS','ABC','ABlower','farmM','farmS','farmC','latin','wallM','wallS','wallC']:
            assert len(enc(s))==9
        assert all(enc(p+y)==enc(p)+enc(y) for y in [en,fr]),(n,k)
    assert enc(' Magnificat')[1:]==enc(' Significat')[1:]==[1104,266]
    assert sum(1 for r in cases() if r[2]=='held')==64*len(ends)
if __name__=='__main__':
    from tokenizers import Tokenizer
    import sys
    t=Tokenizer.from_file(sys.argv[1])
    enc=lambda s:t.encode(s,add_special_tokens=False).ids
    check(enc)
    print(len(ends),len(list(cases())),max(len(enc(x[4]+x[5])) for x in cases()))
    print({k:enc(' '+v) for k,v in ends.items() if v and not k.startswith('short')})
