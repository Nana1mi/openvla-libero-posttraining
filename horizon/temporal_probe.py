"""Factual order and transfer probes, never use evaluation panels for fitting."""
import os,csv,hashlib
from pathlib import Path
import numpy as np
from verify import sha,read,save
assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
out=Path('horizon/temporal_probe')
def order(p,dwell):
    first=[]
    for z in p.T:
        spans=np.flatnonzero(np.convolve(z.astype(int),np.ones(dwell,dtype=int),'valid')==dwell)
        first.append(int(spans[0]) if len(spans) else len(p))
    a,b=first
    return 'none' if a==b==len(p) else 'tie' if a==b else 'A' if a<b else 'B'
def summarize(p):
    assert p.ndim==2 and p.shape[1]==2 and len(p)>=10
    hits=len(p)-np.cumprod(p[::-1].astype(int),axis=0).sum(0)
    stable='none' if not p[-1].all() else 'tie' if hits[0]==hits[1] else 'A' if hits[0]<hits[1] else 'B'
    return dict(first=order(p,1),d3=order(p,3),d10=order(p,10),stable=stable,drop=int((np.diff(p.astype(int),axis=0)<0).any()))
def brier(y,p):return float(np.mean((y-p)**2))
def auc(y,p):
    v=p[y==1][:,None]-p[y==0][None,:]
    return float(((v>0)+.5*(v==0)).mean()) if v.size else ''
def run():
    assert summarize(np.array([[0,1]]*2+[[1,0]]*10+[[1,1]]))==dict(first='B',d3='A',d10='A',stable='A',drop=1)
    assert summarize(np.zeros((12,2),int))['first']=='none'
    rows=[];sources=[];hidden=[];motion=[];seen=set()
    for pool in ['expand','breadth','retest_pool']:
        path=Path('horizon')/pool/'episodes.csv'
        sources.append(dict(path=str(path),sha=sha(path)))
        for r in read(path):
            k=int(r['task'])
            if k not in (2,3):continue
            assert (r['seed'],r['rep']) not in seen;seen.add((r['seed'],r['rep']))
            assert sha(Path(r['file']))==r['sha256']
            with np.load(r['file'],allow_pickle=False) as x:
                pre=x['pre'];p=x['post'];idx=x['idx'];n=len(p);y=int(r['ok'])
                assert pre.shape==p.shape==(n,2) and not pre[0].any() and not p[:-1].all(axis=1).any()
                assert np.array_equal(pre[1:],p[:-1]) and y==int(p[-1].all()) and n==int(r['n'])
                rows.append(dict(pool=pool,task=k,seed=r['seed'],rep=r['rep'],ok=y,at64=int(p[:64].any()),**summarize(p)))
                j,=np.flatnonzero(idx==64)
                hidden.append(x['hidden'][j,0].astype(float))
                motion.append(x['actions'][:64].reshape(8,8,7).mean(1).reshape(-1))
    assert len(rows)==160 and len(set(r['seed'] for r in rows))==40
    summaries=[]
    for name in ['expand','breadth','retest_pool','all']:
        for k in [2,3]:
            group=[r for r in rows if r['task']==k and (name=='all' or r['pool']==name)]
            for field in ['first','d3','d10','stable']:
                cnt=lambda g:sum(r[field]==g for r in group)
                ok=lambda g:sum(r[field]==g and r['ok'] for r in group)
                summaries.append(dict(pool=name,task=k,metric=field,n=len(group),success=sum(r['ok'] for r in group),
                    A=cnt('A'),B=cnt('B'),tie=cnt('tie'),none=cnt('none'),okA=ok('A'),okB=ok('B'),drop_ok=sum(r['drop']*r['ok'] for r in group),
                    layoutsB=len({r['seed'] for r in group if r[field]=='B'}),layoutsOkB=len({r['seed'] for r in group if r[field]=='B' and r['ok']})))
    # Descriptive transport only. Test pool aggregate support inspected before model specification.
    tr=np.array([r['pool']!='retest_pool' for r in rows]);risk=np.array([not r['at64'] for r in rows])
    assert not {r['seed'] for r in rows if r['pool']=='retest_pool'}&{r['seed'] for r in rows if r['pool']!='retest_pool'}
    train=tr & risk;test=~tr & risk
    task=np.array([r['task'] for r in rows])
    results=[];pred=[]
    for target in ['firstB','terminal','orderedB']:
        y=np.array([float(r['first']=='B' if target=='firstB' else r['ok'] if target=='terminal' else (r['first']=='B' and r['ok'])) for r in rows])
        prior=np.array([y[train&(task==k)].mean() for k in task])
        for name,raw in [('task',None),('motion',motion),('hidden',hidden)]:
            p=prior.copy()
            if raw is not None:
                x=np.stack(raw);x=x-x[train].mean(0)
                x/=np.sqrt((x[train]**2).sum()/train.sum())
                kernel=x@x[train].T
                p+=kernel@np.linalg.solve(kernel[train]+np.eye(train.sum()),(y-prior)[train])
                p=p.clip(0,1)
            assert np.isfinite(p).all()
            z=y[test];v=p[test]
            results.append(dict(target=target,model=name,n_train=int(train.sum()),n_test=len(z),pos=int(z.sum()),brier=brier(z,v),auc=auc(z,v)))
            for i in np.flatnonzero(test):
                pred.append(dict(seed=rows[i]['seed'],rep=rows[i]['rep'],task=task[i],target=target,model=name,y=y[i],p=p[i]))
    out.mkdir(exist_ok=True)
    for f,table in [('sources',sources),('rows',rows),('summary',summaries),('forecast',results),('predictions',pred)]:
        p=out/(f+'.csv')
        if p.exists():assert read(p)==[{k:str(v) for k,v in r.items()} for r in table]
        else:save(p,table)
        print(f,sha(p))
    for r in summaries:
        if r['pool']=='all':print(*r.values())
    for r in results:print(*r.values())
if __name__=='__main__':run()
