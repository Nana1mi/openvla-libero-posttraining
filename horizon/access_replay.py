"""Q only. Reproduce terminal evidence, then run a separate scripted withdrawal."""
import sys,os
from pathlib import Path
import numpy as np
from contact_history import fresh,reset,contact,coords,predicates
from verify import read,save,sha
assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
root=Path('horizon/access_eval')
pre=Path('horizon/scope_eval')
def playback(e,k,r,folder):
    f=folder/'raw'/f"{r['seed']}_{r['arm']}.npz"
    assert sha(f)==r['sha256']
    with np.load(f,allow_pickle=False) as x:
        st,xyz,p,c,a=[x[key] for key in ('states','positions','post','contact','actions')]
    assert len(a)==len(st)==len(p)==len(c)==int(r['n'])
    for i,v in enumerate(a):
        np.testing.assert_array_equal(e.get_sim_state(),st[i])
        np.testing.assert_array_equal(coords(e),xyz[i])
        _,reward,_,_=e.step(v.tolist())
        np.testing.assert_array_equal(coords(e),xyz[i+1])
        np.testing.assert_array_equal(contact(e),c[i])
        np.testing.assert_array_equal(predicates(e,k),p[i])
        assert bool(reward>0)==bool(p[i].all())
    return p,c

def test(e,prior,r):
    k,s=int(r['task']),int(r['seed']);reset(e,s)
    playback(e,k,prior,pre)
    d=e.env;robot=d.robots[0]
    def tip():return d.sim.data.site_xpos[robot.eef_site_id].copy()
    x=tip()-coords(e)[1];start=contact(e);a=int(predicates(e,k)[0])
    p,c=playback(e,k,r,root)
    assert int(p[:,1].any())==int(r['placed'])
    f=np.flatnonzero(p[:,1]);i=int(f[0]) if len(f) else -1
    row=dict(task=k,seed=s,arm=r['arm'],sha=r['sha256'],prefix=prior['sha256'],steps=len(p),A=a,startA=int(start[0]),
             startB=int(start[1]),xy_mm=1000*np.linalg.norm(x[:2]),height_mm=1000*x[2],first=i+1,
             at_hit=int(c[i,1]) if i>=0 else -1,terminal=int(c[-1,1]),endB=int(p[-1,1]),endAB=int(p[-1].all()))
    if i<0:return dict(**row,ever_lost=-1,held8=-1,finalB=-1,finalAB=-1,tip_rise_mm=-1,shift_mm=-1,final_touch=-1)
    assert p[-1,1]
    z=tip()[2];b=coords(e)[1];states=[];touch=[]
    for t in range(20):
        e.step([0,0,.20 if t>=8 else 0,0,0,0,-1])
        states.append(predicates(e,k));touch.append(contact(e))
    ok=np.stack(states).astype(bool);hits=np.stack(touch).astype(bool)
    return dict(**row,ever_lost=int(not ok[:,1].all()),held8=int(ok[-8:,1].all() and not hits[-8:,1].any()),
                finalB=int(ok[-1,1]),finalAB=int(ok[-1].all()),tip_rise_mm=1000*(tip()[2]-z),
                shift_mm=1000*np.linalg.norm(coords(e)[1]-b),final_touch=int(hits[-1,1]))
def main():
    assert sha(root/'episodes.csv')=='0846225c258dd93150c79cc9ebe073a6ea011fee417818eee5eb1d0dd5947e44'
    priors={r['seed']:r for r in read(pre/'episodes.csv') if r['arm']=='onlyA'}
    todo=[r for r in read(root/'episodes.csv') if r['phase']=='late']
    path=root/'withdrawal.csv'
    done=read(path) if path.exists() else []
    assert [r['sha'] for r in done]==[r['sha256'] for r in todo[:len(done)]]
    for k in (2,3):
        jobs=[r for r in todo[len(done):] if int(r['task'])==k]
        if not jobs:continue
        e=fresh(k)
        try:
            for r in jobs:
                assert r==todo[len(done)]
                row=test(e,priors[r['seed']],r)
                done.append(row);save(path,done)
                print('verified',len(done),r['seed'],r['arm'],flush=True)
        finally:e.close()
    assert len(done)==32 and sum(int(r['first'])>0 for r in done)==13
    print('verified withdrawal',len(done),sum(int(r['steps'])+192 for r in done),260,sha(path))
if __name__=='__main__':
    assert sys.argv[1:]==['--check']
    main()
