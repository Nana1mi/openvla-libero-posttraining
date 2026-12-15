"""Replay logged controls in non-rendered ControlEnv, never infer contact order from predicates."""
from pathlib import Path
import sys,os,numpy as np
from reset_branch import reset,fresh
from expand import predicates
from verify import read,sha,save
assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
root=Path('horizon/temporal_probe')
def contact(e):
    d=e.env
    return np.array([int(d.check_contact(d.robots[0].gripper.contact_geoms,d.objects_dict[g[1]].contact_geoms)) for g in d.parsed_problem['goal_state']])
def coords(e):
    d=e.env
    return np.stack([d.sim.data.body_xpos[d.obj_body_id[g[1]]].copy() for g in d.parsed_problem['goal_state']])
def first(x):
    ans=[]
    for col in x.T:
        ans.append(int(np.argmax(col))+1 if col.any() else -1)
    a,b=ans
    return ('none' if a==b==-1 else 'tie' if a==b else 'A' if b<0 or 0<a<b else 'B'),a,b
def replay(e,r):
    k,s,j=map(int,(r['task'],r['seed'],r['rep']))
    path=Path('horizon')/r['pool']/'raw'/f'{s}_{j}.npz'
    assert sha(path)==r['sha256']
    with np.load(path,allow_pickle=False) as x:
        p,h,u=x['post'],x['states'],x['actions']
    reset(e,s);start=coords(e);hits=[];motion=[]
    end=int(np.flatnonzero(p.any(1))[0])+1 if p.any() else len(p)
    for i in range(end):
        if not np.array_equal(h[i],e.get_sim_state()):raise ValueError((s,j,i,np.max(np.abs(h[i]-e.get_sim_state()))))
        e.step(u[i].tolist())
        np.testing.assert_array_equal(predicates(e,k),p[i])
        hits.append(contact(e));motion.append(np.linalg.norm(coords(e)-start,axis=1))
    c,ca,cb=first(np.stack(hits));m,ma,mb=first(np.stack(motion)>.02)
    return dict(pool=r['pool'],task=k,seed=s,rep=j,first=r['first'],ok=r['ok'],verified=end,contact=c,cA=ca,cB=cb,
                move2cm=m,tA=ma,tB=mb,move5cm=first(np.stack(motion)>.05)[0],maxA=max(x[0] for x in motion),maxB=max(x[1] for x in motion))
def main():
    data=read(root/'rows.csv');manifest={}
    for pool in ('expand','breadth','retest_pool'):
        manifest.update({(r['seed'],r['rep']):r['sha256'] for r in read(Path('horizon')/pool/'episodes.csv')})
    order=sorted(data,key=lambda r:(r['first']!='B',r['task'],r['seed'],r['rep']))
    path=root/'contacts.csv';done=read(path) if path.exists() else []
    assert [(r['seed'],r['rep']) for r in done]==[(r['seed'],r['rep']) for r in order[:len(done)]]
    if len(done)==len(order):print('verified',len(done));return
    envs={}
    try:
        for r in order[len(done):]:
            k=int(r['task'])
            if k not in envs:envs[k]=fresh(k)
            row=replay(envs[k],dict(r,sha256=manifest[r['seed'],r['rep']]))
            done.append(row);save(path,done)
            if len(done)%8==0 or len(done)==1:print('verified',len(done),row,flush=True)
            if sys.argv[1:]==['--one']:break
    finally:
        for e in envs.values():e.close()
if __name__=='__main__':main()
