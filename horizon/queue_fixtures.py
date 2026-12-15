"""Synthetic O/P tests, in temporary directories outside real episodes. CPU only."""
import os, tempfile, math, contextlib, io
from pathlib import Path
import numpy as np
assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
import isolate_analysis as ia, isolate_eval as ie, scope_eval as se, scope_audit as sa
from draw_check import decode,cfg
from verify import save,sha,read
def reject(f):
    try:f()
    except AssertionError:return
    raise ValueError('corruption accepted')
def isolate(temp):
    old=ia.d
    out=temp/'isolate_eval';out.mkdir()
    (temp/'draw_check').mkdir()
    ia.d=temp
    try:
        assert len(ie.names)==13
        x=np.random.default_rng(9173).integers(0,2,(32,13))
        panel={m:x[:,1+2*j:3+2*j] for j,m in enumerate(ie.methods)}
        panel['base']=np.repeat(x[:,:1],2,axis=1)
        pairs=[]
        for task in (-1,0,1,2,3):
            for i,a in panel.items():
                for j,b in panel.items():
                    if i==j:continue
                    sl=slice(None) if task<0 else slice(8*task,8*(task+1))
                    pairs.append(dict(task=task,method=i,reference=j,**ie.contrast(a[sl],b[sl])))
        save(out/'pairs.csv',pairs)
        rows=[dict(task=i//8,seed=i,initial='mock'+str(i),arm=m,ok=v) for i,block in enumerate(x) for m,v in zip(ie.names,block,strict=True)]
        save(out/'episodes.csv',rows);save(out/'decode.csv',rows);save(temp/'draw_check/isolate_eval_416.csv',rows)
        with contextlib.redirect_stdout(io.StringIO()):ia.analyze()
        results=read(temp/'isolate_contrasts.csv');assert len(results)==10
        for v in results:
            m=v['contrast']
            delta=panel['route']-panel['neg']-panel['teach']+panel['base'] if m=='interaction' else panel[m.split('-')[0]]-panel[m.split('-')[1]]
            assert float(v['delta'])==float(delta.mean()) and float(v['low'])<=float(v['high'])
        assert sum(v['secondary_holm']!='' for v in results)==8
        print('synthetic O passed 416 mock rows, 210 contrasts, 10 diagnostics')
    finally:ia.d=old
def sample(row,tok):
    s=int(row['seed']);j=sa.arms.index(row['arm'])
    n=192 if j==1 and s==118300 else 4
    u=np.random.default_rng(100*s).random((n,7))
    logits=np.zeros((n,7,256),dtype=np.float16)
    idx=5+10*j;logits[:,:,idx]=80
    ids=np.full((n,7),31744+idx)
    z=np.zeros((n+1,2,3));z[:,0,0]=s/1e6;z[1:,1,1]=.06
    c=np.zeros((n,2),int);p=c.copy()
    if n==4:
        c[0,j%2]=1;c[2,1-j%2]=1;p[2,j%2]=1;p[3]=1
    return dict(**row,prompt=np.asarray([tok[row['task'],row['arm']]]),initial='mock'+str(s),positions=z,contact=c,post=p,
                pre=np.vstack([np.zeros((1,2),int),p[:-1]]),states=np.zeros((n,3)),imagesha=np.full(n,'mock'),ids=ids,
                actions=decode(ids,cfg),u=u,logits=logits,stats=np.zeros((n,7,5)))
def scope(temp):
    rows=sa.plan();tok=sa.prompts(rows)
    old=se.root,sa.d,sa.report
    se.root=sa.d=temp/'scope_eval';sa.report=temp/'review'
    (sa.d/'raw').mkdir(parents=True)
    try:
        table=sa.d/'episodes.csv'
        episodes=[]
        for r in rows:
            np.savez(se.path(r),**sample(r,tok))
            episodes.append(se.inspect(r))
            if len(episodes) in (8,128):
                save(table,episodes)
                with contextlib.redirect_stdout(io.StringIO()):
                    se.audit(len(episodes)!=128);sa.audit(rows,tok,len(episodes))
        assert len(read(sa.report/'primary.csv'))==3
        assert read(sa.report/'events_128.csv')[8]['strict']=='unknown'
        # Swap the full prompt while keeping the last token and updating the row hash.
        bad=sample(rows[0],tok);bad['prompt'][0,2]+=1
        np.savez(se.path(rows[0]),**bad)
        episodes[0]['sha256']=sha(se.path(rows[0]));save(table,episodes)
        sa.report=temp/'tamper'
        reject(lambda:sa.audit(rows,tok,128))
        print('synthetic P passed 8 and 128 mock segments; altered prompt rejected')
    finally:se.root,sa.d,sa.report=old
if __name__=='__main__':
    with tempfile.TemporaryDirectory(prefix='simulated-audits-') as tmp:
        isolate(Path(tmp));scope(Path(tmp))
