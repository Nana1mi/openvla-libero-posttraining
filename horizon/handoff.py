"""Post-completion physical check. CPU, no rendering. Only historical development pools."""
import os,sys,hashlib
from pathlib import Path
import numpy as np
from reset_branch import fresh,reset
from expand import tasks,predicates
from verify import read,save,sha
assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
root=Path('horizon/handoff')
def fixed(f,rows):
    if not f.exists():save(f,rows)
    assert read(f)==[{k:str(v) for k,v in r.items()} for r in rows]
def plan():
    rows=[]
    for pool in ['expand','breadth','retest_pool']:
        rows.extend(dict(pool=pool,**r) for r in read(root.parent/pool/'episodes.csv'))
    assert len(rows)==len({(r['seed'],r['rep']) for r in rows})==320
    assert len({r['seed'] for r in rows})==80 and sum(int(r['ok']) for r in rows)==156
    fixed(root/'plan.csv',rows)
    return [r for r in rows if r['ok']=='1']
def physical(e,k):
    d=e.env;goals=d.parsed_problem['goal_state']
    names=[g[1] for j,g in enumerate(goals) if k>=2 or j==tasks[k][-1]]
    xyz=np.stack([d.sim.data.body_xpos[d.obj_body_id[n]].copy() for n in names])
    hit=[int(d.check_contact(d.robots[0].gripper.contact_geoms,d.objects_dict[n].contact_geoms)) for n in names]
    return xyz,max(hit)
def run(e,r,m):
    k=int(r['task']);f=Path(r['file']);assert sha(f)==r['sha256']
    with np.load(f,allow_pickle=False) as x:
        st,g,u,p=[x[a] for a in ('states','grip','actions','post')]
    assert len(u)==int(r['n']) and p[-1].all() and not p[:-1].all(1).any()
    reset(e,int(r['seed']))
    for i,a in enumerate(u):
        assert np.array_equal(st[i],e.get_sim_state()) and np.array_equal(g[i],e.robots[0].gripper.current_action),(f,i)
        e.step(a.tolist());assert np.array_equal(predicates(e,k),p[i])
    sig=hashlib.sha256(b''.join(v.tobytes() for v in (e.get_sim_state(),e.robots[0].gripper.current_action,e.env.sim.data.qacc_warmstart))).hexdigest()
    base,contact=physical(e,k);hist=[];hits=[];motion=[]
    for t in range(32):
        e.step([0,0,.2 if m=='lift' and 8<=t<20 else 0.,0,0,0,-1])
        y,h=physical(e,k);hist.append(predicates(e,k));hits.append(h)
        motion.append(float(np.linalg.norm(y-base,axis=1).max()*1000))
    v=np.stack(hist).astype(int)
    assert v.shape==(32,2) and np.isin(v,[0,1]).all() and np.isfinite(motion).all()
    return dict(task=r['task'],seed=r['seed'],rep=r['rep'],n=r['n'],raw=r['sha256'],arm=m,start=sig,
        initial_contact=contact,tail=''.join(map(str,v.ravel())),hits=''.join(map(str,hits)),
        stable=int(v[-8:].all()),final=int(v[-1].all()),always=int(v.all()),free=int(not any(hits[-8:])),
        peak_mm=max(motion),end_mm=motion[-1])
def main():
    root.mkdir(exist_ok=True)
    cases=plan();f=root/'rows.csv';rows=read(f) if f.exists() else []
    assert len(rows)<=312
    for i,r in enumerate(cases):
        for j,m in enumerate(['pause','lift']):
            pos=2*i+j
            if pos>=len(rows):
                e=fresh(int(r['task']))
                try:a=run(e,r,m)
                finally:e.close()
                rows.append({k:str(v) for k,v in a.items()});save(f,rows)
                if len(rows)%8==0:print('committed',len(rows),flush=True)
            q=rows[pos]
            assert q['raw']==r['sha256'] and q['arm']==m
            if j:
                b=rows[pos-1]
                assert q['start']==b['start'] and q['tail'][:16]==b['tail'][:16] and q['hits'][:8]==b['hits'][:8]
    assert len(rows)==312
    print('verified 312',sha(f))
if __name__=='__main__':main()
