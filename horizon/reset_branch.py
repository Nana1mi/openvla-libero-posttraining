"""Reconstruct the simulator state behind paired seeds without image rendering."""
import os,random,sys,hashlib
from pathlib import Path
import numpy as np
from expand import bddl,predicates
from verify import read,sha,save
assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
from libero.libero import get_libero_path
from libero.libero.envs.env_wrapper import ControlEnv

root=Path('horizon/branch')


def reset(e,s):
    random.seed(s);np.random.seed(s);e.seed(s);e.reset()
    for _ in range(10):e.step([0]*6+[-1])


def fresh(k):
    p=bddl(Path(get_libero_path('bddl_files'))/'libero_10',k)
    return ControlEnv(bddl_file_name=str(p),has_renderer=False,has_offscreen_renderer=False,
                      use_camera_obs=False,camera_names=['agentview'],camera_widths=256,camera_heights=256,hard_reset=True)


def record(e,k,r,mode,prior):
    s=int(r['seed']);reset(e,s)
    p=root/'test'/f'{s}_base.npz';assert sha(p)==r['sha256']
    with np.load(p,allow_pickle=False) as x:
        before=x['states'][0];xyz=x['pre'][0,3:9];action=x['actions'][0];after=x['states'][1]
    current=e.get_sim_state().copy();d=e.env
    coords=np.concatenate([d.sim.data.body_xpos[d.obj_body_id[g[1]]] for g in d.parsed_problem['goal_state']])
    assert hashlib.sha256(xyz.tobytes()).hexdigest()==r['layout']
    state=int(np.array_equal(before,current));pos=int(np.array_equal(xyz,coords))
    e.step(action.tolist());future=int(np.array_equal(after,e.get_sim_state()))
    return dict(task=k,seed=s,prior=prior,mode=mode,same_state=state,same_objects=pos,same_next=future,
                max_xyz_error=float(abs(xyz-coords).max()),episode=r['sha256'])


def main(k):
    assert k in (2,3)
    rows=[r for r in read(root/'episodes.csv') if int(r['task'])==k and r['arm']=='base']
    assert len(rows)==6 and [int(r['seed']) for r in rows]==list(range(98100+100*(k-2),98106+100*(k-2)))
    results=[]
    for i,r in enumerate(rows):
        for mode in (['fresh'] if i<3 else ['fresh','prior_reset']):
            e=fresh(k)
            try:
                prev=int(rows[i-3]['seed']) if mode=='prior_reset' else 0
                if prev:reset(e,prev)
                info=record(e,k,r,mode,prev)
                results.append(info);print(info,flush=True)
            finally:e.close()
    dest=root/f'reset_{k}.csv'
    if dest.exists():assert read(dest)==[{a:str(b) for a,b in r.items()} for r in results]
    else:save(dest,results)


if __name__=='__main__':main(int(sys.argv[1]))
