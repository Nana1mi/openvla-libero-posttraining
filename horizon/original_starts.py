"""Before looking at any held-out outcome, preflight all train and eval layouts without rendering."""
from pathlib import Path
import numpy as np,os,hashlib
from original_pool import root as pool,fixed,read,sha,predicates
from reset_branch import fresh,reset
assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
out=Path('horizon/original_evidence');out.mkdir(exist_ok=True)
def digest(x):return hashlib.sha256(x.tobytes()).hexdigest()
def check():
    rows=[];base={}
    for part in ['train','hold']:
        for r in read(pool/(part+'.csv')):
            k=int(r['task']);s=int(r['seed'])
            if s in base:continue
            e=fresh(k)
            try:
                reset(e,s)
                x=e.get_sim_state().copy()
                assert not predicates(e,k).all()
                assert np.isfinite(x).all()
                # The complete physical qpos includes robot and object coordinates.
                v=e.env.sim.data.qpos.copy()
                rows.append(dict(part=part,task=k,seed=s,state=digest(x),qpos=digest(v),initial_predicates=''.join(map(str,predicates(e,k)))))
                base[s]=x
            finally:e.close()
            if len(rows)%4==0:print('preflight',len(rows),flush=True)
    assert len(rows)==len({r['state'] for r in rows})==len({r['qpos'] for r in rows})==36
    fixed(out/'starts.csv',rows)
    print('checked independent layout starts',sha(out/'starts.csv'))
if __name__=='__main__':check()
