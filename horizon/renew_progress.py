"""Exploratory decomposition of the three arms, after main endpoints. No policy selection."""
from renew_eval import root,read,fixed,path,sha,names
from expand import tasks
import os,numpy as np
assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
def first(h):
    t=np.flatnonzero(h)
    return int(t[0]+1) if len(t) else -1
def main():
    rows=read(root/'episodes.csv');assert len(rows)==len(read(root/'checked_72.csv'))==72
    assert (root/'retention.csv').exists()
    out=[]
    for r in rows:
        f=path(r);assert sha(f)==r['sha256'];k=int(r['task'])
        with np.load(f,allow_pickle=False) as z:p=z['post']
        j=tasks[k][-1] if k<2 else 0
        a,b=p[:,j],p[:,1-j]
        ta,tb=first(a),first(b)
        assert int(r['ok'])==int((a&b).any())
        out.append(dict(task=k,seed=r['seed'],arm=r['arm'],ok=int(r['ok']),tA=ta,tB=tb,
            A=int(ta>0),B=int(tb>0),both_ever=int(ta>0 and tb>0),A_only=int(ta>0 and tb<0),
            B_only=int(tb>0 and ta<0),neither=int(ta<0 and tb<0),lostA=int((a[:-1]>a[1:]).any()),recoveredA=int((a[:-1]>a[1:]).any() and a[-1])))
    fixed(root/'progress.csv',out)
    agg=[]
    for k in [3]:
        for a in names:
            g=[r for r in out if r['task']==k and r['arm']==a];assert len(g)==24
            t=dict(task=k,arm=a,**{m:sum(r[m] for r in g) for m in ['ok','A','B','both_ever','A_only','B_only','neither','lostA','recoveredA']})
            assert t['both_ever']+t['A_only']+t['B_only']+t['neither']==24
            agg.append(t)
    fixed(root/'progress_summary.csv',agg)
    print('verified progress 72')
if __name__=='__main__':main()
