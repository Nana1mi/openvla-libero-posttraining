"""Replay the exact B-only actions with the distractor returned to its initial location."""
import os,sys
from pathlib import Path
import numpy as np
from verify import sha,read,save
from entry_setup import root,setup,digest
out=Path('horizon/transport')
def source():
    p=root/'episodes.csv'
    assert sha(p)=='602f0ce950db2ac18974124a659f4f28b75f4eaadf66e7de795f56fd5d0dc96f'
    rows=[r for r in read(p) if r['arm']=='plate']
    assert len(rows)==16 and sum(int(r['placed']) for r in rows)==6
    return sorted(rows,key=lambda r:(-int(r['placed']),r['seed']))
def load(r):
    f=root/'raw'/(r['seed']+'_plate.npz')
    assert sha(f)==r['sha256']
    with np.load(f,allow_pickle=False) as x:
        return {k:x[k] for k in ('states','actions','contact','positions','post','imagesha','ids','text','prompt')}
def trial(e,r,phase):
    from contact_history import reset,contact,coords,predicates
    x=load(r);s=int(r['seed']);k=int(r['task'])
    reset(e,s);_,meta=setup(e,phase)
    twin,=[q for q in read(root/'twin.csv') if q['seed']==r['seed'] and q['cell']==phase]
    assert all(twin[key]==str(v) for key,v in meta.items())
    start=coords(e);hits=[];b=[];xyz=[];states=[]
    for i,a in enumerate(x['actions']):
        state=e.get_sim_state()
        if phase=='plate':np.testing.assert_array_equal(state,x['states'][i])
        states.append(state.copy())
        e.step(a.tolist());hits.append(contact(e));b.append(predicates(e,k));xyz.append(coords(e))
    c,p,z=np.stack(hits),np.stack(b),np.stack(xyz)
    if phase=='plate':
        for a,v in [(c,x['contact']),(p,x['post']),(z,x['positions'][1:])]:np.testing.assert_array_equal(a,v)
    move=np.linalg.norm(z[:,0]-start[0],axis=-1)
    err=np.linalg.norm(z[:,1]-x['positions'][1:,1],axis=-1)
    return dict(task=k,seed=s,phase=phase,raw=r['sha256'],steps=len(p),states=digest(np.stack(states)),
                post=digest(p.astype(np.int8)),xyz=digest(z),contacts=digest(c.astype(np.int8)),
                first=int(np.argmax(p[:,1]))+1 if p[:,1].any() else 0,final=int(p[-1,1]),A_contact=int(c[:,0].any()),
                A_move_mm=1000*max(move),B_error_mm=1000*max(err),
                eligible=int(phase=='home' and r['placed']=='1' and p[-1,1] and not c[:,0].any() and max(move)<.005))
def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1' and sys.argv[1:]==['--run']
    from contact_history import fresh
    out.mkdir(exist_ok=True);dest=out/'physics.csv';done=read(dest) if dest.exists() else []
    todo=[(r,p) for r in source() for p in ['plate','home']]
    assert [(r['raw'],r['phase']) for r in done]==[(r['sha256'],p) for r,p in todo[:len(done)]]
    es={}
    try:
        for r,p in todo[len(done):]:
            k=int(r['task'])
            if k not in es:es[k]=fresh(k)
            row=trial(es[k],r,p);done.append(row);save(dest,done)
            print(len(done),r['seed'],p,row['final'],row['eligible'],row['B_error_mm'],flush=True)
    finally:
        for e in es.values():e.close()
    assert len(done)==32
    print('verified physics',sum(int(r['steps']) for r in done),sum(int(r['eligible']) for r in done),sha(dest))
if __name__=='__main__':main()
