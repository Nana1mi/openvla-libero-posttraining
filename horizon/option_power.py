"""Synthetic design sensitivity, separate from all robot records. Does not select a protocol."""
import random,math,csv
from pathlib import Path
from functools import lru_cache
C=math.comb
@lru_cache(None)
def tail(rn,rp,cn,cp,observed):
    # Place the cp positive labels, then the cn negative labels, among positive, negative and zero rows.
    total=C(24,cp)*C(24-cp,cn);f=0;allways=0;rz=24-rn-rp
    for a in range(min(rp,cp)+1):
        for b in range(min(rn,cp-a)+1):
            c=cp-a-b
            if c>rz:continue
            w=C(rp,a)*C(rn,b)*C(rz,c)
            for d in range(min(rp-a,cn)+1):
                for e in range(min(rn-b,cn-d)+1):
                    g=cn-d-e
                    if g>rz-c:continue
                    ways=w*C(rp-a,d)*C(rn-b,e)*C(rz-c,g)
                    allways+=ways
                    if a-b-d+e>=observed:f+=ways
    assert allways==total
    return f/total
def test(x,z):
    k=sum(a*b for a,b in zip(x,z))
    win=sum(a==b==1 for a,b in zip(x,z));lose=sum(a==b==-1 for a,b in zip(x,z))
    # swap - best = (2 sum D0 D1 - |sum(D0+D1)|)/4
    gap=(2*k-abs(sum(x)+sum(z)))/4
    if min(win,lose)<2 or gap<2 or 24*k<=sum(x)*sum(z):return False
    return tail(x.count(-1),x.count(1),z.count(-1),z.count(1),k)<=.1
def main():
    assert tail(12,12,12,12,24)==1/C(24,12) and tail(12,12,12,12,-24)==1
    tab=[]
    n=4000
    for mode in ['independent','shared']:
        for gap in [0,.2,.4,.6]:
            r=random.Random(16122028)
            wins=0
            for _ in range(n):
                u=[];v=[]
                for i in range(24):
                    h=gap/2*(1 if r.random()<.5 else -1)
                    for a in [u,v]:
                        x=r.random();y=r.random()
                        if mode=='shared':y=x
                        a.append(int(x<.65+h)-int(y<.65-h))
                wins+=int(test(u,v))
            tab.append(dict(coupling=mode,branch_gap=gap,oracle_gain=gap/2,trials=n,passed=wins,rate=wins/n))
    p=Path(__file__).resolve().parent/'option'/'synthetic_sensitivity.csv'
    if not p.exists():
        with p.open('x',encoding='utf8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(tab[0]),lineterminator='\n');w.writeheader();w.writerows(tab)
    assert list(csv.DictReader(p.open(encoding='utf8')))==[{k:str(v) for k,v in r.items()} for r in tab]
    print('verified synthetic design sensitivity only')
if __name__=='__main__':main()
