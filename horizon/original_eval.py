"""Six policies, paired random numbers, independent new starts, fixed terminal checkpoint."""
import os,sys,time,math,itertools,numpy as np
from pathlib import Path
from original_pool import tasks,cap,bddl,predicates,fixed,sha,save,read,uuid,root as pool,commands,draws
from original_fit import root as fitroot,arms
root=Path('horizon/original_eval');names=['base']+arms
def plan():
    return [dict(**r,arm=a) for r in read(pool/'hold.csv') for a in names]
def path(r):return root/'raw'/(r['seed']+'_'+r['arm']+'.npz')
def prepare():
    import torch
    root.mkdir(exist_ok=True);(root/'raw').mkdir(exist_ok=True)
    assert len(plan())==192 and len({r['seed'] for r in plan()})==32
    fixed(root/'plan.csv',plan())
    records=read(fitroot/'updates.csv');assert [r['arm'] for r in records]==arms
    for r in read(pool/'source.csv'):assert sha(Path(r['path']))==r['sha256']
    w=[torch.zeros(256,4096)]
    for r in records:
        p=Path(r['path']);assert sha(p)==r['sha256']
        a=torch.load(p,map_location='cpu',weights_only=True)
        assert a['step']==int(r['step']) and a['delta'].isfinite().all()
        w.append(a['delta'])
    fs=[pool/'source.csv',pool/'episodes.csv',root/'plan.csv',fitroot/'updates.csv',fitroot/'source.csv',root.parent/'original_eval.py']
    fixed(root/'source.csv',[dict(path=str(f),sha256=sha(f)) for f in fs])
    return torch.stack(w)
def inspect(r,verify=False):
    p=path(r)
    with np.load(p,allow_pickle=False) as z:
        assert all(str(z[k])==v for k,v in r.items())
        n=len(z['ids']);pre=z['pre'];post=z['post'];y=int(z['ok'])
        assert (y or n==cap) and 0<n<=cap and y==int(post[-1].all())
        assert not post[:-1].all(1).any() and not pre[0].all() and np.array_equal(pre[1:],post[:-1])
        assert np.array_equal(z['u'],np.random.default_rng(int(r['noise'])).random((n,7)))
        assert n==len(z['imagesha'])==len(z['states'])==len(z['actions']) and np.isfinite(z['states']).all()
        a=dict(**r,initial=str(z['initial']),image=str(z['imagesha'][0]),ok=y,n=n,goals=int(post[-1].sum()),sha256=sha(p))
        if not verify:return a
        return a,dict(seed=r['seed'],arm=r['arm'],sha256=a['sha256'],cmd_error=commands(z['ids'],z['actions']),**draws(z['logits'],z['ids'],z['u'],z['stats'],r['arm']=='base'))
def run(w):
    assert os.environ['CUDA_VISIBLE_DEVICES']==uuid
    from collect import Native,file,reset,image,OffScreenRenderEnv,digest
    table=root/'episodes.csv';rows=read(table) if table.exists() else [];todo=plan()
    assert len(rows)%24==0 and len(rows)<=192 and set((root/'raw').iterdir())=={path(r) for r in rows}
    for r,a in zip(rows,todo):assert r=={k:str(v) for k,v in inspect(a).items()}
    pi=Native();w=w.cuda().repeat(4,1,1)
    for off in range(len(rows),192,24):
        batch=todo[off:off+24];k=int(batch[0]['task']);pi.ids=pi.prompt(tasks[k][1])
        es=[];obs=[];sig=[];hist=[[] for _ in batch];start=time.monotonic()
        u=np.stack([np.random.default_rng(int(r['noise'])).random((cap,7)) for r in batch])
        try:
            for j,r in enumerate(batch):
                assert r['arm']==names[j%6] and int(r['task'])==k
                e=OffScreenRenderEnv(bddl_file_name=str(bddl(file.parent,k)),camera_names=['agentview'],camera_widths=256,camera_heights=256,hard_reset=True)
                es.append(e);o=reset(e,int(r['seed']));obs.append(o)
                sig.append(digest(e.get_sim_state(),o['agentview_image'],e.robots[0].gripper.current_action,e.env.sim.data.qacc_warmstart))
                assert sig[-1]==sig[j-j%6] and not predicates(e,k).all()
            assert len(set(sig))==4
            live=list(range(24))
            for t in range(cap):
                imgs=[image(o) for o in obs];a,ids,stats,logits,_=pi.act(imgs,u[:,t],delta=w);again=[]
                for j in live:
                    e=es[j];r=batch[j];state=e.get_sim_state().copy();pre=predicates(e,k)
                    obs[j],reward,_,_=e.step(a[j].tolist());post=predicates(e,k);ok=int(e.check_success())
                    assert ok==int(reward>0)==int(post.all())
                    hist[j].append((state,pre,post,digest(imgs[j]),ids[j].copy(),a[j].copy(),stats[j].copy(),logits[j].copy()))
                    if not ok and t+1<cap:again.append(j);continue
                    d={s:np.stack(v) for s,v in zip('states pre post imagesha ids actions stats logits'.split(),zip(*hist[j]))}
                    f=path(r);tmp=f.with_suffix('.part.npz');assert not f.exists() and not tmp.exists()
                    np.savez(tmp,**r,**d,u=u[j,:t+1],ok=ok,initial=sig[j]);tmp.replace(f);hist[j]=None
                live=again
                if t%80==0:print('held',off,k,t,len(live),round(time.monotonic()-start,2),flush=True)
                if not live:break
            rows.extend(inspect(r) for r in batch);save(table,rows);print('committed',len(rows),flush=True)
        finally:
            for e in es:e.close()
def audit(partial):
    rows=read(root/'episodes.csv');n=len(rows)
    assert n%24==0 and 0<n<=192 and (partial or n==192)
    seen={};checked=[];train={r['initial'] for r in read(pool/'episodes.csv')}
    for r,t in zip(rows,plan()):
        v,c=inspect(t,True)
        assert {k:str(a) for k,a in v.items()}==r and r['initial'] not in train
        assert seen.setdefault(r['seed'],(r['initial'],r['image']))==(r['initial'],r['image'])
        checked.append(c)
    assert len(set(seen.values()))==len(seen)==n//6
    fixed(root/f'checked_{n}.csv',checked)
    if partial:print('verified partial',n);return
    assert set((root/'raw').iterdir())=={path(r) for r in rows}
    summary=[];pairs=[]
    for g in ['all','0','1','2','3']:
        sub=[r for r in rows if g in ('all',r['task'])]
        ix={(r['seed'],r['arm']):int(r['ok']) for r in sub}
        seeds=sorted({s for s,a in ix})
        for a in names:
            summary.append(dict(group=g,arm=a,n=len(seeds),success=sum(ix[s,a] for s in seeds),steps=sum(int(r['n']) for r in sub if r['arm']==a)))
        for b,a in itertools.combinations(names,2):
            z=[ix[s,a]-ix[s,b] for s in seeds];m=len(z)-z.count(0)
            p=sum(math.comb(m,j) for j in range(m+1) if abs(2*j-m)>=abs(sum(z)))/2**m
            pairs.append(dict(group=g,contrast=a+'-'+b,n=len(z),wins=z.count(1),losses=z.count(-1),ties=z.count(0),delta=sum(z)/len(z),p=p))
    fixed(root/'summary.csv',summary);fixed(root/'pairs.csv',pairs)
    print('verified 192 held-out',sha(root/'episodes.csv'))
if __name__=='__main__':
    w=prepare()
    if sys.argv[1:]==['--run']:run(w)
    elif sys.argv[1]=='--audit':audit('--partial' in sys.argv)
