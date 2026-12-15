"""Full episode training data. Do not use any of these layouts as test cases."""
from pathlib import Path
import hashlib
import numpy as np
from verify import sha,save,read

root=Path('horizon/expand')
tasks=[('KITCHEN_SCENE4','put the black bowl in the bottom drawer of the cabinet and close it',('close','in'),1),
       ('KITCHEN_SCENE6','put the yellow and white mug in the microwave and close it',('in','close'),0),
       ('LIVING_ROOM_SCENE5','put the white mug on the left plate and put the yellow and white mug on the right plate',('on','on'),None),
       ('LIVING_ROOM_SCENE6','put the white mug on the plate and put the chocolate pudding to the right of the plate',('on','on'),None)]
cap=520
stride=8
repeats=4

def bddl(parent,k):
    scene,instruction,_,_=tasks[k]
    p=parent/(scene+'_'+instruction.replace(' ','_')+'.bddl')
    assert '(:language '+instruction+')' in p.read_text()
    return p

def predicates(e,k):
    d=e.env;goals=d.parsed_problem['goal_state']
    assert tuple(g[0].lower() for g in goals)==tasks[k][2],goals
    return np.array([int(d._eval_predicate(g)) for g in goals],dtype=np.int8)

def progress(k,post):
    j=tasks[k][-1]
    reached=post.any(1) if j is None else post[:,j].astype(bool)
    closed_empty=np.zeros(len(post),dtype=bool) if j is None else (post[:,1-j]==1)&~reached
    idx=np.flatnonzero(reached)
    return dict(first=int(idx[0])+1 if len(idx) else -1,empty_close=int(closed_empty.any()),
                lost=int((reached[:-1]&~reached[1:]).any()),goals=int(post[-1].sum()))

def check(path,k,s,r):
    with np.load(path,allow_pickle=False) as x:
        n=len(x['reward']);ok=int(x['ok']);assert int(x['task'])==k and int(x['seed'])==s and int(x['rep'])==r
        assert 0<n<=cap and (ok or n==cap)
        assert int((x['post'][-1]==1).all())==ok==int(x['reward'][-1]>0)
        assert not (x['reward'][:-1]>0).any() and not x['post'][:-1].all(1).any()
        np.testing.assert_array_equal(x['pre'][1:],x['post'][:-1])
        np.testing.assert_array_equal(x['u'],np.random.default_rng(100*s+r).random((n,7)))
        ix=np.arange(0,n,stride);np.testing.assert_array_equal(x['idx'],ix)
        assert x['hidden'].shape==(len(ix),7,4096) and x['rgb'].shape==(len(ix),224,224,3)
        assert x['pre'].shape==x['post'].shape==(n,2) and np.isin(x['post'],[0,1]).all()
        np.testing.assert_array_equal(x['imagesha'][ix],[hashlib.sha256(rgb.tobytes()).hexdigest() for rgb in x['rgb']])
        assert x['logits'].shape==(n,7,256) and x['ids'].shape==(n,7)
        assert all(len(x[a])==n for a in ('actions','pre','post','states','imagesha','stats','grip'))
        assert np.isfinite(x['hidden']).all() and np.isfinite(x['logits']).all() and np.isfinite(x['actions']).all()
        assert (np.abs(x['actions'][:,6])==1).all()
        assert x['ids'].min()>=31744 and x['ids'].max()<32000
        return dict(task=k,seed=s,rep=r,initial=str(x['initial']),ok=ok,n=n,frames=len(ix),**progress(k,x['post']),file=str(path),sha256=sha(path))

def collect(pi,k):
    from collect import reset,OffScreenRenderEnv,digest,image,file,time
    path=bddl(file.parent,k);pi.ids=pi.prompt(tasks[k][1]);es=[];obs=[];raw=root/'raw'
    seeds=list(range(97100+100*k,97104+100*k));batch=[(s,r) for s in seeds for r in range(repeats)]
    noise=np.stack([np.random.default_rng(100*s+r).random((cap,7)) for s,r in batch])
    initial=[];hist=[[] for _ in batch];rows=[];start=time.monotonic()
    try:
        for i,(s,r) in enumerate(batch):
            e=OffScreenRenderEnv(bddl_file_name=str(path),camera_names=['agentview'],camera_widths=256,camera_heights=256,hard_reset=True)
            es.append(e);o=reset(e,s);obs.append(o)
            initial.append(digest(e.get_sim_state(),o['agentview_image'],e.robots[0].gripper.current_action,e.env.sim.data.qacc_warmstart))
            assert initial[i]==initial[i-r] and not predicates(e,k).all()
            if not i:print('task',k,sha(path),tasks[k][1],e.env.parsed_problem['goal_state'])
        assert len(set(initial))==len(seeds)
        live=list(range(len(es)))
        for t in range(cap):
            pics=[image(o) for o in obs];act,ids,stats,z,h=pi.act(pics,noise[:,t]);again=[]
            for i in live:
                e=es[i];s,r=batch[i];pre=predicates(e,k);state=e.get_sim_state().copy();grip=e.robots[0].gripper.current_action.copy()
                obs[i],reward,_,_=e.step(act[i].tolist());post=predicates(e,k);ok=int(e.check_success())
                assert ok==int(reward>0)==int(post.all())
                hist[i].append((state,grip,pre,post,digest(pics[i]),act[i],ids[i],stats[i],z[i],reward,
                                h[i].copy() if t%stride==0 else None,pics[i] if t%stride==0 else None))
                if not ok and t+1<cap:again.append(i);continue
                keys='states grip pre post imagesha actions ids stats logits reward hidden rgb'.split()
                data={key:np.stack(v[::stride] if key in ('hidden','rgb') else v) for key,v in zip(keys,zip(*hist[i]))}
                dst=raw/f'{s}_{r}.npz';tmp=dst.with_suffix('.part.npz')
                np.savez(tmp,**data,task=k,seed=s,rep=r,initial=initial[i],ok=ok,u=noise[i,:t+1],idx=np.arange(0,t+1,stride))
                tmp.replace(dst);rows.append(check(dst,k,s,r));hist[i]=None
            live=again
            if t%80==0:print('collect',k,t,len(live),round(time.monotonic()-start,2))
            if not live:break
        assert len(rows)==len(batch)
        print('complete',k,sum(r['ok'] for r in rows),sum(r['first']>0 for r in rows),time.monotonic()-start)
        return sorted(rows,key=lambda row:(row['seed'],row['rep']))
    finally:
        for e in es:e.close()

def main():
    from collect import Native,file
    (root/'raw').mkdir(parents=True,exist_ok=True);p=root/'episodes.csv';rows=read(p) if p.exists() else []
    for r in rows:assert sha(Path(r['file']))==r['sha256']
    pi=Native()
    for k in range(len(tasks)):
        bddl(file.parent,k);done=[r for r in rows if int(r['task'])==k]
        if done:
            assert [(int(r['seed']),int(r['rep'])) for r in done]==[(s,j) for s in range(97100+100*k,97104+100*k) for j in range(repeats)]
            continue
        rows+=collect(pi,k);save(p,rows)
    assert len(rows)==64 and len({r['initial'] for r in rows})==16

if __name__=='__main__':main()
