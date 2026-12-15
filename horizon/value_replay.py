"""CPU only. Replay equal-length candidate lists at verified common starts."""
from pathlib import Path
import os,sys,numpy as np,hashlib
from verify import read,save,sha
assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
root=Path('horizon/value');root.mkdir(exist_ok=True)
def plan():
    rows=[]
    for pool in ('expand','breadth','retest_pool'):
        for r in read(Path('horizon')/pool/'episodes.csv'):
            if r['task'] in ('2','3'):
                assert int(r['n'])>=192
                rows.append(dict(pool=pool,src=r['file'],**{k:r[k] for k in ('task','seed','rep','initial','sha256')}))
    assert len(rows)==160
    for s in {r['seed'] for r in rows}:
        z=[r for r in rows if r['seed']==s]
        assert len(z)==4 and len({r['initial'] for r in z})==1 and sorted(r['rep'] for r in z)==list('0123')
    return rows
def record(e,r):
    from contact_history import reset,predicates,coords,contact
    f=Path(r['src']);assert sha(f)==r['sha256']
    with np.load(f,allow_pickle=False) as a:
        st,u,g,p=[a[k][:192] for k in ('states','actions','grip','post')]
    reset(e,int(r['seed']));z=[coords(e)];c=[]
    for i in range(192):
        assert np.array_equal(st[i],e.get_sim_state())
        assert np.array_equal(g[i],e.robots[0].gripper.current_action)
        e.step(u[i].tolist())
        assert np.array_equal(predicates(e,int(r['task'])),p[i])
        z.append(coords(e));c.append(contact(e))
    return dict(**r,ctrl=u,xyz=np.stack(z),hits=np.stack(c),placed=p,start=st[0])
def verify(f,r):
    with np.load(f,allow_pickle=False) as a:
        assert all(str(a[k])==v for k,v in r.items())
        for k,shape in [('ctrl',(192,7)),('xyz',(193,2,3)),('hits',(192,2)),('placed',(192,2))]:
            assert a[k].shape==shape and np.isfinite(a[k]).all()
        for k in ('hits','placed'):assert np.isin(a[k],[0,1]).all()
        return dict(**r,output=sha(f),state=hashlib.sha256(a['start'].tobytes()+a['xyz'][0].tobytes()).hexdigest())
def main():
    from contact_history import fresh
    t=root/'manifest.csv';old=read(t) if t.exists() else []
    todo=plan();rows=[];envs={};states={}
    assert len(old)<=len(todo)
    try:
        for j,r in enumerate(todo):
            f=root/(r['seed']+'_'+r['rep']+'.npz')
            if not f.exists():
                assert j>=len(old)
                k=int(r['task'])
                if k not in envs:envs[k]=fresh(k)
                tmp=f.with_suffix('.part.npz');assert not tmp.exists()
                np.savez(tmp,**record(envs[k],r));tmp.replace(f)
            v=verify(f,r)
            assert states.setdefault(r['seed'],v['state'])==v['state']
            rows.append(v)
            if j<len(old):assert v==old[j]
            else:save(t,rows)
            if j==0 or j%8==7:print('verified',j+1,flush=True)
    finally:
        for e in envs.values():e.close()
    assert len(set(states.values()))==40
    print('done value_replay',sha(t),flush=True)
if __name__=='__main__':
    assert sys.argv[1:]==['--run']
    main()
