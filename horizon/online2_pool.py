from online2_common import *
stride=1
repeats=8
arm=sys.argv[1]
assert arm in arms
root=home/arm/'pool'
def prepare():
    manifest()
    root.mkdir(exist_ok=True,parents=True)
    fixed(root/'train.csv',read(home/'train.csv'))
    fixed(root/'source.csv',read(home/'source.csv')+[dict(path=str(fit0/(arm+'.pt')),sha256=sha(fit0/(arm+'.pt')))])
def check(path,k,s,r):
    with np.load(path,allow_pickle=False) as x:
        assert str(x['arm'])==arm and x['old'].dtype==np.float32 and x['logits'].dtype==np.float32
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

def collect(pi,k,delta):
    from collect import reset,OffScreenRenderEnv,digest,image,file,time
    path=bddl(file.parent,k);pi.ids=pi.prompt(tasks[k][1]);es=[];obs=[];raw=root/'raw'
    seeds=list(range(131100+100*k,131101+100*k));batch=[(s,r) for s in seeds for r in range(repeats)]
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
            pics=[image(o) for o in obs];act,ids,stats,old,h,z=pi.act(pics,noise[:,t],delta=delta);again=[]
            for i in live:
                e=es[i];s,r=batch[i];pre=predicates(e,k);state=e.get_sim_state().copy();grip=e.robots[0].gripper.current_action.copy()
                obs[i],reward,_,_=e.step(act[i].tolist());post=predicates(e,k);ok=int(e.check_success())
                assert ok==int(reward>0)==int(post.all())
                hist[i].append((state,grip,pre,post,digest(pics[i]),act[i],ids[i],stats[i],z[i],old[i],reward,
                                h[i].copy() if t%stride==0 else None,pics[i] if t%stride==0 else None))
                if not ok and t+1<cap:again.append(i);continue
                keys='states grip pre post imagesha actions ids stats logits old reward hidden rgb'.split()
                data={key:np.stack(v[::stride] if key in ('hidden','rgb') else v) for key,v in zip(keys,zip(*hist[i]))}
                dst=raw/f'{s}_{r}.npz';tmp=dst.with_suffix('.part.npz')
                assert not tmp.exists() and not dst.exists()
                np.savez(tmp,**data,arm=arm,task=k,seed=s,rep=r,initial=initial[i],ok=ok,u=noise[i,:t+1],idx=np.arange(0,t+1,stride))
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
    from collect import file
    from online2_native import Logged
    (root/'raw').mkdir(parents=True,exist_ok=True);p=root/'episodes.csv';rows=read(p) if p.exists() else []
    for r in rows:assert sha(Path(r['file']))==r['sha256']
    assert set((root/'raw').iterdir())=={Path(r['file']) for r in rows}
    assert os.environ['CUDA_VISIBLE_DEVICES']==uuid
    pi=Logged();delta=parent(arm)['delta'].cuda().repeat(8,1,1)
    for k in range(len(tasks)):
        bddl(file.parent,k);done=[r for r in rows if int(r['task'])==k]
        if done:
            assert [(int(r['seed']),int(r['rep'])) for r in done]==[(s,j) for s in range(131100+100*k,131101+100*k) for j in range(repeats)]
            continue
        rows+=collect(pi,k,delta);save(p,rows);print('committed',len(rows),flush=True)
    assert len(rows)==32 and len({r['initial'] for r in rows})==4


def audit(partial=False):
    rows=read(root/'episodes.csv');n=len(rows)
    assert n%8==0 and 0<n<=32 and (partial or n==32)
    checks=[];seen=set()
    import torch
    delta=parent(arm)['delta']
    prev={r['initial'] for f in ('original_pool','original_eval') for r in read(home.parent/f/'episodes.csv')}
    previous=read(home/arms[0]/'pool'/'episodes.csv') if arm!=arms[0] else rows
    for r,t in zip(rows,read(root/'train.csv')):
        k,s,j=map(int,[t['task'],t['seed'],t['rep']]);p=root/'raw'/f'{s}_{j}.npz'
        assert {key:str(v) for key,v in check(p,k,s,j).items()}==r
        with np.load(p,allow_pickle=False) as x:
            sig=(r['initial'],x['imagesha'][0],x['states'][0].tobytes(),x['grip'][0].tobytes())
            if j==0:ref=sig;assert sig[0] not in seen;seen.add(sig[0])
            assert sig==ref
            assert r['initial']==previous[len(checks)]['initial'] and r['initial'] not in prev
            rec=torch.from_numpy(x['logits']).view(-1,256)+torch.from_numpy(x['hidden']).float().view(-1,4096)@delta.T
            diff=float((rec-torch.from_numpy(x['old']).view(-1,256)).abs().max())
            assert diff<5e-5,diff
            checks.append(dict(max_reconstruction=diff,seed=s,rep=j,ok=r['ok'],n=r['n'],cmd_error=commands(x['ids'],x['actions']),**fp32(x['old'],x['ids'],x['u'],x['stats'])))
    fixed(root/f'checked_{n}.csv',checks)
    print('verified pool',n,sum(int(r['n']) for r in rows),sha(root/'episodes.csv'))
if __name__=='__main__':
    prepare()
    if sys.argv[2:]==['--run']:main()
    elif sys.argv[2]=='--audit':audit('--partial' in sys.argv)
    else:assert sys.argv[2:]==['--prepare']
