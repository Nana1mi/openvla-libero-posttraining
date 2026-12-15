"""Uniform finite-pool allocations. Enumerate distinct layouts and ordered replicate pairs."""
import random, csv, itertools
from pathlib import Path
from statistics import mean
d=Path(__file__).resolve().parent
rows=[r for n in ['expand','breadth','retest_pool'] for r in csv.DictReader((d/n/'episodes.csv').open(encoding='utf8'))]
def task(k):
    ix={}
    for r in rows:
        if int(r['task'])==k:ix.setdefault(r['seed'],[]).append(int(r['ok']))
    a=list(ix.values());assert len(a)==20 and all(len(z)==4 for z in a)
    p=list(map(mean,a));f=[1-x for x in p]
    r=[mean((1-x)*y for x,y in itertools.permutations(z,2)) for z in a]
    pair=lambda u,v:mean(u[i]*v[j] for i,j in itertools.permutations(range(len(a)),2))
    b=mean(p);h=mean(r);q=pair(f,p);j=pair(f,r)
    exact={'fresh':(16*b,16*b,0),'retry':(16*b+8*(h-q),16*b+8*(h-q),8*h),
           'shuffle':(16*b+h-q,16*b+h+7*j-8*q,h+7*j),'repeat':(16*b,8*b+8*h,8*h)}
    rnd=random.Random(16122026+k);n=20000
    check={arm:[0,0,0] for arm in exact}
    for _ in range(n):
        slots=rnd.sample(a,16)
        first,v=zip(*(rnd.sample(z,2) for z in slots[:8]))
        w=[rnd.choice(z) for z in slots[8:]]
        t=[1-x for x in first]
        for arm,m in zip(exact,[[0]*8,t,rnd.sample(t,8),[1]*8]):
            c=sum(first);covered=c;rescued=0
            for x,y,u,z in zip(first,v,w,m):
                c+=y if z else u
                covered+=y*(1-x) if z else u
                rescued+=y*(1-x)*z
            for i,u in enumerate([c,covered,rescued]):check[arm][i]+=u
    for arm,values in exact.items():
        err=max(abs(y/n-x) for x,y in zip(values,check[arm]))
        assert err<.08,err
        yield dict(task=k,arm=arm,success=values[0],covered=values[1],rescued=values[2],MC_max_error=err)
data=[r for k in range(4) for r in task(k)]
out=d/'retry/expectation.csv'
if not out.exists():
    with out.open('x',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n');w.writeheader();w.writerows(data)
assert list(csv.DictReader(out.open(encoding='utf8')))==[{k:str(v) for k,v in r.items()} for r in data]
for a in ['fresh','retry','shuffle','repeat']:
    print(a,[round(sum(r[x] for r in data if r['arm']==a),4) for x in ('success','covered','rescued')])
print('largest simulation error',max(r['MC_max_error'] for r in data))
