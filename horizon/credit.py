"""Sequential non-rendering 2x2 interventions. Reads no held-out data."""
from reset_branch import reset,fresh
from expand import predicates
from verify import read,save,sha
from draw_check import commands
import os,hashlib
import numpy as np
from pathlib import Path
assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
root=Path('horizon/credit')
def fixed(p,rows):
    if not p.exists():save(p,rows)
    assert read(p)==[{k:str(v) for k,v in r.items()} for r in rows]
def select():
    data=[]
    for name in ['expand','breadth','retest_pool']:
        for r in read(root.parent/name/'episodes.csv'):
            if r['rep']!='0':continue
            f=Path(r['file']);assert sha(f)==r['sha256']
            with np.load(f,allow_pickle=False) as z:
                n=int(r['n']);u=z['actions'];commands(z['ids'],u)
                assert len(u)==n and str(z['initial'])==r['initial'] and str(z['seed'])==r['seed']
                a=z['logits'][:,6].astype(float);assert a.shape==(n,256) and np.isfinite(a).all()
                w=np.exp(a-a.max(-1,keepdims=True));p=w[:,:65].sum(1)/w.sum(1)
                score=np.minimum(p,1-p);v=np.minimum(score[:-1],score[1:])[:n-33]
                t=int(np.argmax(v))
                assert 0<=t<=n-34 and 0<=v[t]<=.5
                data.append(dict(**r,t=t,minimum=v[t],open0=p[t],open1=p[t+1],sign0=int(u[t,6]),sign1=int(u[t+1,6])))
    assert len({r['initial'] for r in data})==len({r['seed'] for r in data})==len(data)==80
    assert [sum(r['task']==k for r in data) for k in '0123']==[20]*4
    fixed(root/'plan.csv',data);return data
def digest(*v):return hashlib.sha256(b''.join(x.tobytes() for x in v)).hexdigest()
def trial(e,r,m):
    k=int(r['task']);t=r['t'];n=int(r['n'])
    reset(e,int(r['seed']))
    with np.load(r['file'],allow_pickle=False) as z:
        u=z['actions'];st=z['states'];g=z['grip'];p=z['post']
    assert int(p[-1].all())==int(r['ok']) and not p[:-1].all(1).any()
    edited=u.copy();when=n
    for j in [0,1]:
        if m[j]=='1':edited[t+j,6]*=-1;when=min(when,t+j)
    assert np.array_equal(edited[:,:6],u[:,:6]) and int((edited!=u).sum())==m.count('1')
    count=0;after='';ctrl='';start='';hit=[-1,-1]
    for i,a in enumerate(edited):
        grip=e.robots[0].gripper.current_action
        if i<=when:
            assert np.array_equal(st[i],e.get_sim_state()) and np.array_equal(g[i],grip),(r['seed'],m,i)
        if i==t:start=digest(st[i],grip,e.env.sim.data.qacc_warmstart)
        _,reward,_,_=e.step(a.tolist())
        h=predicates(e,k);y=int(h.all())
        assert y==int(reward>0)==int(e.check_success())
        if i<when:assert np.array_equal(h,p[i])
        if t<=i<=t+1:count+=int(m[i-t])
        if i==t+1:
            after=digest(e.get_sim_state())
            ctrl=str(round(float(e.robots[0].gripper.current_action[0]),6))
        for j in range(2):
            if h[j] and hit[j]<0:hit[j]=i+1
        if y:break
    assert start and (y or i+1==n)
    if m=='00':assert i+1==n and y==int(r['ok'])
    return dict(seed=r['seed'],task=k,sha256=r['sha256'],mask=m,t=t,start=start,applied=count,post=after,ctrl=ctrl,
                hit0=hit[0],hit1=hit[1],n=i+1,y=y,final=''.join(map(str,h.astype(int))))
def main():
    root.mkdir(exist_ok=True)
    data=select();table=root/'rows.csv';rows=read(table) if table.exists() else []
    assert len(rows)<=320
    for i,r in enumerate(data):
        for j,m in enumerate(['00','10','01','11']):
            pos=4*i+j
            if pos==len(rows):
                e=fresh(int(r['task']))
                try:q=trial(e,r,m)
                finally:e.close()
                rows.append({k:str(v) for k,v in q.items()});save(table,rows)
                if len(rows)%8==0:print('committed',len(rows),flush=True)
            b=rows[pos]
            assert b['seed']==r['seed'] and b['mask']==m and b['sha256']==r['sha256'] and b['start']==rows[4*i]['start']
    print('verified credit',len(rows),sha(table))
if __name__=='__main__':main()
