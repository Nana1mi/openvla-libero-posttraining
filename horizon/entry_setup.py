"""Factorial start states, with a non-rendered CPU twin for every cell."""
import os,sys,hashlib
from pathlib import Path
import numpy as np
from verify import sha,save,read
root=Path('horizon/entry_eval')
def seeds(k):return range(119100+100*k,119108+100*k)
cells=['home','plate','near','both']
def digest(x):return hashlib.sha256(x.tobytes()).hexdigest()

def setup(e,cell):
    assert cell in cells
    placed=cell in ('plate','both');near=cell in ('near','both')
    d=e.env;sim=d.sim;x=sim.data;robot=d.robots[0]
    goals=d.parsed_problem['goal_state']
    assert goals[0][1:] and tuple(goals[0][1:])==('porcelain_mug_1','plate_1')
    def xyz(name):return x.body_xpos[d.obj_body_id[name]].copy()
    def eef():return x.site_xpos[robot.eef_site_id].copy()
    def items():return np.stack([xyz(g[1]) for g in goals])
    def hit():return [int(d.check_contact(robot.gripper.contact_geoms,d.objects_dict[g[1]].contact_geoms)) for g in goals]
    original=items();before=eef();plate=xyz('plate_1')
    if placed:
        j='porcelain_mug_1_joint0'
        pose=x.get_joint_qpos(j).copy()
        assert pose.shape==(7,)
        pose[:3]=plate+[0.,0.,.024]
        x.set_joint_qpos(j,pose)
    sim.forward()
    acts=[];p=[];track=[]
    for i in range(28):
        step=np.clip((original[1]-eef())*22,-.35,.35) if near else np.zeros(3)
        step[2]=0
        action=step.tolist()+[0,0,0,-1]
        obs,reward,_,_=e.step(action)
        assert not any(hit()) and reward==0
        p.append([int(d._eval_predicate(g)) for g in goals])
        acts.append(action);track.append(np.r_[eef(),items().ravel(),xyz('plate_1')])
    assert not any(r[1] for r in p)
    assert all(r[0]==int(placed) for r in p[-8:])
    assert np.linalg.norm(items()[1]-original[1])<.0001
    assert np.linalg.norm(xyz('plate_1')-plate)<.002
    assert np.linalg.norm((eef()-(original[1] if near else before))[:2])<.004
    assert abs(eef()[2]-before[2])<.01
    return obs,dict(initial=digest(e.get_sim_state()),layout=digest(original),prefix=digest(np.array(acts)),
                    trace=digest(np.array(track)),state=digest(items()),A=int(placed),
                    eef=eef().tolist(),B=items()[1].tolist(),plate=xyz('plate_1').tolist())

def preflight():
    from reset_branch import reset,fresh
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
    root.mkdir(exist_ok=True)
    prior={r['seed'] for p in root.parent.glob('*/episodes.csv') if p.parent!=root for r in read(p) if 'seed' in r}
    assert not prior.intersection(str(s) for k in (2,3) for s in seeds(k))
    rows=[]
    for k in (2,3):
        e=fresh(k)
        try:
            for s in seeds(k):
                trial={}
                for cell in cells:
                    reset(e,s)
                    _,m=setup(e,cell)
                    trial[cell]=m
                    rows.append(dict(seed=s,task=k,cell=cell,**m))
                assert len({r['layout'] for r in trial.values()})==1
                for a,b in [('home','plate'),('near','both')]:
                    for key in ['eef','B','plate']:
                        assert np.linalg.norm(np.array(trial[a][key])-trial[b][key])<(.002 if key=='plate' else .0001)
                for a,b in [('home','near'),('plate','both')]:
                    for key in ['B','plate']:
                        assert np.linalg.norm(np.array(trial[a][key])-trial[b][key])<.0001
                print('verified setup',s,flush=True)
        finally:e.close()
    assert len(rows)==64 and len({r['layout'] for r in rows})==16
    target=root/'twin.csv'
    if target.exists():assert read(target)==[{k:str(v) for k,v in r.items()} for r in rows]
    else:save(target,rows)
    print('verified twin',len(rows),sha(target),sha(Path(__file__)))
if __name__=='__main__':
    assert sys.argv[1:]==['--prepare']
    preflight()
