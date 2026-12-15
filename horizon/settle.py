"""Replay first-hit trajectories exactly, then apply 20 zero-motion controls on CPU."""
import os
import random
import sys
from pathlib import Path
import numpy as np
from verify import read, save, sha
from expand import bddl, predicates

assert os.environ['CUDA_VISIBLE_DEVICES'] == '-1'
from libero.libero import get_libero_path
from libero.libero.envs.env_wrapper import ControlEnv

source = Path('horizon/expand/episodes.csv')
root = Path('horizon/settle')


def replay(e, r):
    k, s = int(r['task']), int(r['seed'])
    random.seed(s)
    np.random.seed(s)
    e.seed(s)
    e.reset()
    for _ in range(10):
        e.step([0]*6+[-1])
    p = Path(r['file'])
    assert sha(p)==r['sha256']
    with np.load(p,allow_pickle=False) as x:
        states, grips, actions, post = (x[key] for key in ['states','grip','actions','post'])
    assert len(states)==len(actions)==len(grips)==len(post)==int(r['n'])
    for i,action in enumerate(actions):
        np.testing.assert_array_equal(e.get_sim_state(), states[i], err_msg=f'{s} step {i}')
        np.testing.assert_array_equal(e.robots[0].gripper.current_action,grips[i])
        _,reward,_,_ = e.step(action.tolist())
        np.testing.assert_array_equal(predicates(e,k),post[i])
        assert int(reward>0)==int(i==len(states)-1)
    assert e.check_success()
    command = int(actions[-1,6])
    assert abs(command)==1
    trace=[]
    for _ in range(20):
        _,reward,_,_=e.step([0]*6+[command])
        pair=predicates(e,k)
        assert bool(reward>0)==bool(pair.all())==bool(e.check_success())
        trace.append(pair)
    flags=np.stack(trace).all(1)
    return dict(task=k,seed=s,rep=r['rep'],n=len(actions),command=command,
                column0=''.join(str(int(a)) for a,b in trace),column1=''.join(str(int(b)) for a,b in trace),
                held10=int(flags[:10].all()),held20=int(flags.all()),end20=int(flags[-1]),
                good_steps=int(flags.sum()),source=r['sha256'])


def run(smoke):
    assert sha(source)=='c16b1d7b5bbc901da54eb67d0e230ebfcdb7afa4b2eec3cc0eb57d631e403794'
    rows=[r for r in read(source) if int(r['ok'])]
    assert len(rows)==29
    root.mkdir(exist_ok=True)
    name=root/('fresh_smoke.csv' if smoke else 'fresh.csv')
    if smoke:rows=rows[:1]
    done=read(name) if name.exists() else []
    assert [d['source'] for d in done]==[r['sha256'] for r in rows[:len(done)]]
    for r in rows[len(done):]:
        k=int(r['task'])
        path=bddl(Path(get_libero_path('bddl_files'))/'libero_10',k)
        e=ControlEnv(bddl_file_name=str(path),has_renderer=False,has_offscreen_renderer=False,
                     use_camera_obs=False,camera_names=['agentview'],camera_widths=256,camera_heights=256,hard_reset=True)
        try:
            d=replay(e,r)
            print(d,flush=True)
            done.append(d)
            save(name,done)
        finally:e.close()
    assert len(done)==len(rows)
    print('verified',len(rows),'exact replays',sha(name))


if __name__=='__main__':
    assert sys.argv[1:] in (['--smoke'],['--full'])
    run('--smoke' in sys.argv)
