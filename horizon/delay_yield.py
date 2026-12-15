"""Descriptive layout bootstrap, fixed at the prespecified 192-step landmark."""
from pathlib import Path
import csv,random
d=Path(__file__).resolve().parent
def load(name):
    with (d/name).open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def stat(v):
    t,y,b,c,u,z=map(sum,zip(*v))
    return (1-c/t,1-u/y,1-z/b,(u*t)/(y*c)-1)
def main():
    raw=[r for a in ['expand','breadth','retest_pool'] for r in load(a+'/episodes.csv')]
    assert len(raw)==320 and min(int(r['n']) for r in raw)>192
    g=[];audit=load('delay/screen.csv')
    for k in '0123':
        sub=[]
        for s in sorted({r['seed'] for r in raw if r['task']==k}):
            rows=[r for r in raw if r['seed']==s];assert len(rows)==4
            n=sum(int(r['n']) for r in rows);y=sum(int(r['ok']) for r in rows)
            keep=[r for r in rows if 0<int(r['first'])<=192]
            c=192*(4-len(keep))+sum(int(r['n']) for r in keep);u=sum(int(r['ok']) for r in keep)
            sub.append((n,y,int(y>0),c,u,int(u>0)))
        assert len(sub)==20
        for i,m in enumerate(['all','progress192']):
            a,=[r for r in audit if r['task']==k and r['method']==m]
            assert list(map(sum,zip(*sub)))[3*i:3*i+3]==[int(a[key]) for key in ('steps','success','covered')]
        g.append(sub)
    flat=sum(g,[]);ref=stat(flat)
    rng=random.Random(1921512)
    sims=[stat([rng.choice(sub) for sub in g for _ in range(20)]) for i in range(10000)]
    labels=['decision_saving','success_lost','coverage_lost','relative_yield_gain']
    rows=[]
    for key,mid,x in zip(labels,ref,zip(*sims)):
        v=sorted(x);rows.append(dict(metric=key,estimate=mid,low=v[249],high=v[9749]))
    print(*rows,sep='\n')
    name='delay/uncertainty.csv';f=d/name
    if not f.exists():
        with f.open('w',encoding='utf8',newline='') as h:
            w=csv.DictWriter(h,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    assert load(name)==[{k:str(v) for k,v in t.items()} for t in rows]
if __name__=='__main__':main()
