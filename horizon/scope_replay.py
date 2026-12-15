"""CPU-only, non-rendering physics replay. Never modify the rollout data."""
from pathlib import Path
import os,sys
import numpy as np
from contact_history import fresh,reset,contact,coords,predicates
from verify import read,save,sha
assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
source=Path('horizon/scope_eval')
out=Path('horizon/scope_review')
def replay(env,r,old):
    k=int(r['task']);s=int(r['seed'])
    f=(Path('horizon/branch/test') if old else source/'raw')/(str(s)+'_'+r['arm']+'.npz')
    assert sha(f)==r['sha256']
    with np.load(f,allow_pickle=False) as x:
        h=x['states'];a=x['actions'];p=x['post'][:,-2:];b=x['pre'][:,-2:];c=x['contact']
        z=x['pre'][:,3:9].reshape(-1,2,3) if old else x['positions']
    assert len(h)==len(a)==len(c)==int(r['n'])
    reset(env,s);n=min(192,len(a))
    for i in range(n):
        np.testing.assert_array_equal(h[i],env.get_sim_state())
        np.testing.assert_array_equal(coords(env),z[i])
        np.testing.assert_array_equal(b[i],predicates(env,k))
        if old:np.testing.assert_array_equal(c[i],contact(env))
        _,reward,_,_=env.step(a[i].tolist())
        np.testing.assert_array_equal(p[i],predicates(env,k))
        assert bool(p[i].all())==bool(reward>0)==bool(env.check_success())
        if not old:
            np.testing.assert_array_equal(c[i],contact(env))
            np.testing.assert_array_equal(coords(env),z[i+1])
    return dict(task=k,seed=s,arm=r['arm'],steps=n,raw_sha=r['sha256'],timing='pre' if old else 'post')
def main(old):
    if old:
        data=read(Path('horizon/branch/episodes.csv'))
        todo=[r for r in data if r['arm']=='base' and r['seed'] in ('98100','98200')]
        assert len(todo)==2
    else:
        data=read(source/'episodes.csv')
        review=read(out/'events_128.csv')
        assert len(data)==len(review)==128
        assert all(r['sha256']==s['raw_sha'] for r,s in zip(data,review))
        todo=[r for r in data if r['arm'] in ('onlyB','guardB')]
        assert len(todo)==32 and len({(r['seed'],r['arm']) for r in todo})==32
    dst=out/('legacy_replay.csv' if old else 'primary_replay.csv')
    done=read(dst) if dst.exists() else []
    assert len(done)<=len(todo)
    for r,t in zip(done,todo):
        assert r['raw_sha']==t['sha256'] and int(r['steps'])==min(int(t['n']),192) and r['seed']==t['seed'] and r['arm']==t['arm']
    for k in (2,3):
        jobs=[r for r in todo[len(done):] if int(r['task'])==k]
        if not jobs:continue
        e=fresh(k)
        try:
            for r in jobs:
                assert r==todo[len(done)]
                row=replay(e,r,old);done.append(row);save(dst,done)
                print('replayed',len(done),row['seed'],row['arm'],row['steps'])
        finally:e.close()
    assert len(done)==len(todo)
    print('verified replay',len(done),sum(int(x['steps']) for x in done),sha(dst))
if __name__=='__main__':
    assert sys.argv[1:] in (['--legacy'],['--primary'])
    main(sys.argv[1:]==['--legacy'])
