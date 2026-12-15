"""Exact sensitivity of ONLY the primary gate. No robot outcomes are read."""
from math import comb
from ready_check import fixed,compare

def chance(w,l,n=24):
    total=keep=0.
    for wins in range(n+1):
        for losses in range(n+1-wins):
            ties=n-wins-losses
            prob=comb(n,wins)*comb(n-wins,losses)*w**wins*l**losses*(1-w-l)**ties
            r=compare([1]*wins+[0]*(losses+ties),[0]*wins+[1]*losses+[0]*ties)
            total+=prob
            if r["net"]>=4 and r["p"]<=0.10:keep+=prob
    assert abs(total-1)<1e-12
    return keep

if __name__=='__main__':
    assert chance(0,0)==0 and chance(1,0)==1
    assert compare([1]*4,[0]*4)["p"]==.125
    rows=[]
    for w,l in [(.1,.1),(.2,.2),(.2,.1),(.3,.1),(.4,.1),(.5,.1)]:
        rows.append(dict(win=w,loss=l,expected_net=f"{24*(w-l):.2f}",primary_pass=f"{chance(w,l):.6f}"))
    fixed("synthetic_sensitivity",rows)
    for r in rows:print(r)
