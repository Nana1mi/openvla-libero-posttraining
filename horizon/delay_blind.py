"""Additional prefix validation; no arm outcomes or comparisons printed."""
from delay_eval import *
def check(n):
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
    assert n in range(12,181,12)
    rows=read(root/'episodes.csv')[:n];assert len(rows)==n
    seen={};prior={r['initial'] for r in source()};checks=[]
    for t,row in zip(plan(),rows):
        v,c=inspect(t,True)
        assert {k:str(a) for k,a in v.items()}==row
        assert row['initial'] not in prior
        assert seen.setdefault(row['seed'],(row['initial'],row['image']))==(row['initial'],row['image'])
        assert c['tokens']==7*int(row['n'])
        checks.append(c)
    assert len(seen)==len(set(seen.values()))==((n+59)//60)*12
    for k in [60,120,180]:
        f=root/f'checked_{k}.csv'
        if k<=n and f.exists():
            assert [{key:str(val) for key,val in r.items()} for r in checks[:k]]==read(f)
    fixed(root/f'blind_{n}.csv',checks)
    print('blindly verified',n,'boundaries',sum(int(r['boundary']) for r in checks),'grip',sum(int(r['grip_boundary']) for r in checks))
if __name__=='__main__':check(int(sys.argv[1]))
