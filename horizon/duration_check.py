"""Retrospective stability sensitivity on already audited historical placements."""
import os,sys,itertools
import numpy as np
from witness import root,out,sha,read,freeze

def timing(p,h,k):
    streak=0
    for i in range(h):
        streak=streak+1 if p[i] else 0
        if streak==k:
            gap=max((sum(1 for _ in values) for ok,values in itertools.groupby(p[i:h+1]) if not ok),default=0)
            return i,gap
    return -1,-1

def run():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1' and sys.argv[1:]==['--check']
    for n in range(2,10):
        for p in itertools.product([0,1],repeat=n):
            for k in (1,2,4,8,16):
                i,g=timing(p,n-1,k)
                bits=''.join(map(str,p))
                j=bits[:-1].find('1'*k)
                assert (i,g)==((-1,-1) if j<0 else (j+k-1,max(map(len,bits[j:].split('1')))))
    rs=[];summary=[]
    for r in read(out/'release.csv'):
        if r['placed']!='A' or r['ok']!='1':continue
        f=root/r['pool']/'test'/(r['seed']+'_'+r['arm']+'.npz')
        assert sha(f)==r['sha256'] and r['released']=='1'
        with np.load(f,allow_pickle=False) as z:
            p=z['pre'][:,-2].astype(bool); h=int(r['contact'])
            for k in (1,2,4,8,16):
                i,gap=timing(p,h,k)
                if k==1:assert i==int(r['first']) and int(gap>0)==int(r['lost_by_first'])
                rs.append(dict(task=r['task'],seed=r['seed'],pool=r['pool'],arm=r['arm'],k=k,met=i,first_touch=h,
                               longest_gap=gap,current=int(p[h]),sha256=r['sha256']))
    assert len(rs)==326*5
    freeze('duration.csv',rs)
    for task in ('2','3'):
        for k in (1,2,4,8,16):
            sub=[r for r in rs if r['task']==task and r['k']==k]
            agg=dict(task=task,k=k,n=len(sub),missing=sum(r['met']<0 for r in sub))
            for m in (1,2,4,8,16):
                group=[r for r in sub if r['longest_gap']>=m]
                agg['gap'+str(m)]=len(group)
                agg['layouts'+str(m)]=len({r['seed'] for r in group})
            print(*agg.values())
            summary.append(agg)
    freeze('duration_summary.csv',summary)
if __name__=='__main__':run()
