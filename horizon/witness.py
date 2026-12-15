"""Post-hoc contact evidence audit. Never load the current O or P data."""
import sys, os, math, itertools
from pathlib import Path
from collections import Counter
import numpy as np
from verify import sha,read,save
root=Path('horizon')
cohorts=['branch','breadth_eval','sign_eval','clause_eval','retest_eval','persist_eval']
out=root/'witness'
def certify(t,obs):
    # t is the first placement time. obs maps observed control times to touch bits.
    assert all(type(i) is int and i>=0 and bit in (0,1) for i,bit in obs.items())
    if t is None:return 'violation' if any(obs.values()) else 'unknown'
    assert t>=0
    if any(i<t and bit for i,bit in obs.items()):return 'violation'
    if not all(i in obs for i in range(t+1)):return 'unknown'
    return 'tie' if obs[t] else 'met'
def tests():
    total=0
    for n in range(1,7):
        for masked in itertools.product((-1,0,1),repeat=n):
            z={j:q for j,q in enumerate(masked) if q>=0}
            choices=[(v,) if v!=-1 else (0,1) for v in masked]
            full=list(itertools.product(*choices))
            for t in range(n):
                possible={'violation' if any(x[:t]) else 'tie' if x[t] else 'met' for x in full}
                assert certify(t,z)==(next(iter(possible)) if len(possible)==1 else 'unknown')
                total+=1
    assert certify(None,{2:1})=='violation' and certify(None,{0:0})=='unknown'
    print('exhaustive sparse cases',total)
def freeze(name,rows):
    p=out/name
    if p.exists():assert read(p)==[{k:str(v) for k,v in r.items()} for r in rows]
    else:save(p,rows)
    print(name,len(rows),sha(p))
def run():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
    out.mkdir(exist_ok=True); rows=[];src=[]
    for job in cohorts:
        d=root/job;table=d/'episodes.csv'
        src.append(dict(path=str(table),sha=sha(table)))
        for r in read(table):
            if r['task'] not in ('2','3'):continue
            f=d/'test'/(r['seed']+'_'+r['arm']+'.npz');assert sha(f)==r['sha256']
            with np.load(f,allow_pickle=False) as z:
                pre=z['pre'];p=z['post'][:,-2:];c=z['contact']
                assert c.shape==p.shape and np.isin(c,[0,1]).all() and np.isin(p,[0,1]).all()
                assert not pre[0,-2:].any() and np.array_equal(pre[1:,-2:],p[:-1]) and int(r['ok'])==int(p[-1].all())
                assert c.shape[0]==int(r['n']) and pre.shape==(len(p),11)
                # First touch from stored pre-action contact. Placement p[t-1] follows action t.
                t0=np.flatnonzero(p.any(1))
                if not len(t0) or p[t0[0]].sum()!=1:continue
                t=int(t0[0])+1
                a=int(p[t-1].argmax());b=1-a
                obs={i:int(bit) for i,bit in enumerate(c[:t+1,b])}
                y=certify(t,obs)
                if y=='unknown':assert t==len(p)
                xyz=pre[:t,3:9].reshape(t,2,3)[:,b]
                dist=np.linalg.norm(xyz-pre[:t,:3],axis=1)
                assert np.isfinite(dist).all()
                hit=c[:t,b].astype(bool);num=int(hit.sum())
                assert (num>0)==(y=='violation')
                rec=dict(pool=job,task=r['task'],seed=r['seed'],arm=r['arm'],ok=int(r['ok']),group='base' if r['arm']=='base' else 'adapted',
                         first='AB'[a],t=t,y=y,count=num,first_hit=int(np.argmax(hit)) if num else -1,sha256=r['sha256'])
                idx=np.argsort(dist,kind='stable')
                for budget in (1,4,8):
                    q=min(t,budget)
                    fixed=np.floor((np.arange(q)+.5)*t/q).astype(int)
                    assert len(np.unique(fixed))==q
                    for name,order in [('near',idx[:q]),('uniform',fixed)]:
                        tag=certify(t,{int(i):obs[int(i)] for i in order})
                        assert tag in ('violation','unknown')
                        rec[name+str(budget)]=int(tag=='violation')
                    rec['random'+str(budget)]=1-math.comb(t-num,q)/math.comb(t,q)
                # Exact expected detection if one phase is chosen uniformly for every kth frame.
                for stride in (8,32,64):
                    rec['stride'+str(stride)]=len(set(np.flatnonzero(hit)%stride))/stride
                rows.append(rec)
    freeze('sources.csv',src);freeze('events.csv',rows)
    report=[]
    for group,first,success in itertools.product(('base','adapted'),('A','B'),('all','success')):
        sub=[r for r in rows if r['group']==group and r['first']==first and (success=='all' or r['ok'])]
        bad=[r for r in sub if r['y']=='violation']
        fields=[k for k in rows[0] if k.startswith(('near','uniform','random','stride'))]
        rep=dict(group=group,first=first,subset=success,n=len(sub),layouts=len({r['seed'] for r in sub}),
                 **{k:sum(r['y']==k for r in sub) for k in ['met','tie','violation','unknown']},
                 bad_layouts=len({r['seed'] for r in bad}),**{k:sum(r[k] for r in bad) for k in fields})
        report.append(rep)
        print(group,first,success,'n,met,bad,layouts',len(sub),rep['met'],len(bad),rep['bad_layouts'],'detected k1 near/random; k4 near/random; stride8',*(round(rep[k],2) for k in ('near1','random1','near4','random4','stride8')))
    freeze('summary.csv',report)
if __name__=='__main__':
    tests()
    if sys.argv[1:]==['--run']:run()
    else:assert sys.argv[1:]==['--test']
