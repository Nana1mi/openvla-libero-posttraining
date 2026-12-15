"""Pairing sensitivity of first-update policies on the refreshed pool, not the held-out evaluation.
No teacher labels or logits needed. Analyze independent episode draws within the identical start only.
"""
from pathlib import Path
from math import comb
from fractions import Fraction as Q
from collections import defaultdict
from online2_panel import read, save, names
root=Path(__file__).resolve().parent/'online2'
def distribution(a,b):
    # Conditional overlap with a uniform permutation, given two marginal success counts in 8.
    d={j:Q(comb(a,j)*comb(8-a,b-j),comb(8,b)) for j in range(max(0,a+b-8),min(a,b)+1)}
    assert sum(d.values())==1 and sum(j*w for j,w in d.items())==Q(a*b,8)
    return d
def combine(a,b):
    out=defaultdict(Q)
    for i,p in a.items():
        for j,q in b.items():out[i+j]+=p*q
    assert sum(out.values())==1
    return out
def describe(pair,group,n,f,x,t,pmf):
    assert 0<x<n and t in pmf
    shared=Q(t,x);cross=Q(sumval(pmf)*8-t,7*x)
    expected=sumval(pmf)
    p=sum(w for j,w in pmf.items() if abs(j-expected)>=abs(t-expected))
    return dict(pair=pair,group=group,n=n,F=f,comparator=x,both=t,expected_overlap=float(expected),
        coincident_success=float(shared),distinct_draw_success=float(cross),gap=float(shared-cross),
        shared_discordances=f+x-2*t,distinct_draw_discordances=float(Q(f+x)-2*cross*x),
        net=f-x,p_abs_deviation=float(p))
def sumval(d):return sum(j*w for j,w in d.items())
def main():
    raw={a:read(root/a/'pool'/'episodes.csv') for a in names[1:]}
    assert all(len(v)==32 for v in raw.values())
    plan=read(root/'train.csv')
    assert len({t['noise'] for t in plan})==32
    for a in names[1:]:
        assert read(root/a/'pool'/'train.csv')==plan
        for u,v,p in zip(raw[a],raw['srpo'],plan):
            assert all(u[k]==v[k] for k in ('seed','initial','rep','task'))
            assert all(u[k]==p[k] for k in ('seed','rep','task'))
    out=[]
    for a in names[1:-1]:
        allpmf={0:Q(1)};F=X=T=0;pair='srpo-'+a
        for g in range(4):
            idx=range(8*g,8*g+8)
            assert len({raw[a][i]['initial'] for i in idx})==1
            y=[int(raw['srpo'][i]['ok']) for i in idx]
            x=[int(raw[a][i]['ok']) for i in idx]
            f=sum(y);b=sum(x);t=sum(r*s for r,s in zip(y,x))
            pmf=distribution(f,b)
            rec=describe(pair,str(g),8,f,b,t,pmf)
            literal=sum(y[i]*x[j] for i in range(8) for j in range(8) if i!=j)
            assert abs(literal/(7*b)-rec['distinct_draw_success'])<1.e-12
            out.append(rec);allpmf=combine(allpmf,pmf);F+=f;X+=b;T+=t
        out.append(describe(pair,'all',32,F,X,T,allpmf))
        print(out[-1])
    save(root/'draw_pairing.csv',out)
if __name__=='__main__':main()
