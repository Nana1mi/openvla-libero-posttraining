"""Exact conditional same-policy contrasts and hypothetical paired-test power."""
from collections import Counter
from itertools import combinations, product
from math import comb, sqrt
from pathlib import Path
from verify import read, save, sha

root=Path('horizon')


def differences(y,m):
    pool=set(range(4));assert len(y)==4 and set(y)<={0,1}
    dist=Counter(sum(y[i] for i in a)-sum(y[i] for i in b)
                 for a in combinations(sorted(pool),m) for b in combinations(sorted(pool-set(a)),m))
    assert sum(dist.values())==comb(4,m)*comb(4-m,m)
    assert all(dist[k]==dist[-k] for k in dist)
    return dist


def noise(groups,m):
    counts=Counter({0:1});discord=0
    for y in groups:
        part=differences(y,m);merged=Counter()
        discord+=1-part[0]/sum(part.values())
        for i,v in counts.items():
            for j,w in part.items():merged[i+j]+=v*w
        counts=merged
    n=len(groups); total=sum(counts.values()); denom=m*n
    assert sum(k*v for k,v in counts.items())==0
    sd=sqrt(sum(k*k*v for k,v in counts.items())/total)/denom
    def tail(k):return sum(v for i,v in counts.items() if abs(i)>=k)/total
    return dict(layouts=n,per_side=m,mean_disagree=discord/n,sd=sd,
                abs_ge_1_layout=tail(m),abs_ge_2_layouts=tail(2*m),abs_ge_3_layouts=tail(3*m))


def binomial(n,p):
    assert 0<=p<=1
    pmf=[comb(n,j)*p**j*(1-p)**(n-j) for j in range(n+1)]
    assert abs(sum(pmf)-1)<1e-10
    return pmf


def rejection(n,theta):
    # Two-sided exact sign test on n discordant pairs. Integer comparison at alpha=.05.
    bound=0;end=-1
    for k in range(n//2+1):
        bound+=comb(n,k)
        if 40*bound>2**n:break
        end=k
    if end<0:return 0.
    pmf=binomial(n,theta)
    return sum(pmf[:end+1])+sum(pmf[n-end:])


def main():
    assert differences([0,1,0,1],1)==Counter({-1:4,0:4,1:4})
    assert differences([0,1,0,1],2)==Counter({-2:1,0:4,2:1})
    assert rejection(5,.5)==0 and rejection(6,.5)==2/64 and rejection(6,1)==1
    assert all(rejection(n,.5)<=.05+1e-12 for n in range(301))
    index=root/'expand/episodes.csv';assert sha(index)=='c16b1d7b5bbc901da54eb67d0e230ebfcdb7afa4b2eec3cc0eb57d631e403794'
    records=read(index);groups=[];stats=[];powers=[]
    for s in sorted({int(r['seed']) for r in records}):
        rows=[r for r in records if int(r['seed'])==s]
        assert [int(r['rep']) for r in rows]==list(range(4)) and len({r['initial'] for r in rows})==1
        groups.append((int(rows[0]['task']),[int(r['ok']) for r in rows]))
    assert len(groups)==16
    for k,m in product([-1,0,1,2,3],[1,2]):
        ys=[y for task,y in groups if k==-1 or k==task]
        stats.append(dict(task=k,**noise(ys,m)))
        if k==-1: print(stats[-1])
    for discord,effect in product([.2,.35,.5],[0.,.1,.15]):
        theta=.5*(1+effect/discord)
        reject=[rejection(i,theta) for i in range(501)]
        for n in range(4,501,4):
            power=sum(r*w for r,w in zip(reject,binomial(n,discord)))
            assert 0<=power<=1+1e-10 and (effect or power<=.05+1e-12)
            powers.append(dict(discord=discord,effect=effect,n=n,power=power))
        valid=[r['n'] for r in powers if r['discord']==discord and r['effect']==effect and r['power']>=.8]
        if effect: print('d, effect, power24, first n >= .8',discord,effect,powers[-120]['power'],min(valid,default=None))
    dest=root/'noise_design';dest.mkdir(exist_ok=True)
    for filename,rows in [('noise',stats),('power',powers)]:
        path=dest/(filename+'.csv')
        if path.exists():assert read(path)==[{k:str(v) for k,v in row.items()} for row in rows]
        else:save(path,rows)
        print(filename,sha(path))


if __name__=='__main__':main()
