"""Frozen single-control intervention, then identical continuation policy with fresh paired draws."""
from original_teacher import question,mode,root as tr
from original_pool import read,save,sha,fixed,root as pool,predicates,bddl,tasks,uuid,commands,draws
from pathlib import Path
import time,os,sys,hashlib,numpy as np
root=Path('horizon/original_correction')
def build():
    root.mkdir(exist_ok=True);(root/'raw').mkdir(exist_ok=True)
    rows=read(tr/'routes.csv');assert len(rows)==32;plan=[]
    for k in range(4):
        for r in [x for x in rows if x['sdpo']=='1' and int(x['task'])==k][:2]:
            f=pool/'raw'/(r['seed']+'_'+r['rep']+'.npz')
            assert sha(f)==r['student'] and r['ok']=='0'
            with np.load(f,allow_pickle=False) as a:
                pre=a['pre'];m=mode(k,int(r['first']),pre)
                assert len(m)==520
                for t in (96,256):
                    j=int(m[t]);col=1-j if k==0 else j
                    assert not pre[t,col]
                    for arm in ('student','teacher'):
                        plan.append(dict(task=k,seed=int(r['seed']),rep=int(r['rep']),src=str(f),raw=r['student'],t=t,arm=arm,
                            prompt=question(k,j) if arm=='teacher' else tasks[k][1],col=col,noise=int(r['seed'])*10000+int(r['rep'])*1000+t+17))
    assert plan and len(plan)<=32
    fixed(root/'plan.csv',plan)
    files=[tr/'routes.csv',tr/'cache.csv',root/'plan.csv',root.parent/'original_correction.py',root.parent/'original_correction.md']
    fixed(root/'source.csv',[dict(path=str(f),sha256=sha(f)) for f in files])
    return read(root/'plan.csv')
def addr(r):return root/'raw'/('_'.join(r[k] for k in ('seed','rep','t','arm'))+'.npz')
def inspect(r,audit=False):
    p=addr(r)
    with np.load(p,allow_pickle=False) as a:
        assert all(str(a[k])==v for k,v in r.items())
        post=a['post'];pre=a['pre'];n=len(post);assert 1<=n<=96 and (n==96 or post[-1].all()) and not post[:-1].all(1).any()
        assert np.array_equal(pre[1:],post[:-1]) and not pre[0,int(r['col'])]
        assert np.array_equal(a['u'],np.random.default_rng(int(r['noise'])).random((n,7)))
        with np.load(r['src'],allow_pickle=False) as x:
            t=int(r['t']);assert np.array_equal(a['states'][0],x['states'][t]) and a['im'][0]==x['imagesha'][t]
        row=dict(**r,n=n,initial=str(a['initial']),ok=int(post[-1].all()),end=int(post[-1].sum()),target=int(post[:,int(r['col'])].any()),
            retained=int(post[:,pre[0].astype(bool)].all()),start=int(pre[0].sum()),H=float(a['stats'][0,:,1].mean()),
            action=hashlib.sha256(a['actions'][0].tobytes()).hexdigest(),sha256=sha(p))
        if not audit:return row
        return row,dict(sha256=row['sha256'],cmd_error=commands(a['ids'],a['actions']),**draws(a['logits'],a['ids'],a['u'],a['stats'],True))
def run(plan):
    assert os.environ['CUDA_VISIBLE_DEVICES']==uuid
    from collect import Native,file,OffScreenRenderEnv,reset,image,digest
    pi=Native();table=root/'episodes.csv';rows=read(table) if table.exists() else []
    assert set((root/'raw').iterdir())=={addr(r) for r in rows}
    for i,r in enumerate(rows):assert r=={k:str(v) for k,v in inspect(plan[i]).items()}
    for k in range(4):
        batch=[r for r in plan if int(r['task'])==k]
        if not batch or all(addr(r).exists() for r in batch):continue
        assert not any(addr(r).exists() for r in batch)
        es=[];obs=[];hist=[[] for r in batch];sigs=[]
        try:
            for r in batch:
                e=OffScreenRenderEnv(bddl_file_name=str(bddl(file.parent,k)),camera_names=['agentview'],camera_widths=256,camera_heights=256,hard_reset=True)
                es.append(e);o=reset(e,int(r['seed']));t=int(r['t'])
                with np.load(r['src'],allow_pickle=False) as x:
                    s,g,a=x['states'],x['grip'],x['actions']
                    for i in range(t+1):
                        assert np.array_equal(e.get_sim_state(),s[i]) and np.array_equal(e.robots[0].gripper.current_action,g[i])
                        if i<t:o,*_=e.step(a[i].tolist())
                    assert digest(image(o))==x['imagesha'][t]
                obs.append(o);sigs.append(digest(e.get_sim_state(),o['agentview_image'],e.robots[0].gripper.current_action,e.env.sim.data.qacc_warmstart))
            assert sigs[0::2]==sigs[1::2]
            u=np.stack([np.random.default_rng(int(r['noise'])).random((96,7)) for r in batch])
            live=list(range(len(batch)))
            for t in range(96):
                pics=[image(o) for o in obs]
                if not t:
                    first=[]
                    for r,pic,noise in zip(batch,pics,u):
                        pi.ids=pi.prompt(r['prompt'])
                        first.append(pi.act([pic],noise[0:1])[:4])
                    a,ids,h,l=[np.concatenate(x) for x in zip(*first)]
                    pi.ids=pi.prompt(tasks[k][1])
                else:a,ids,h,l,_=pi.act(pics,u[:,t])
                again=[]
                for j in live:
                    e=es[j];s=e.get_sim_state().copy();p=predicates(e,k)
                    obs[j],reward,_,_=e.step(a[j].tolist());z=predicates(e,k)
                    assert bool(z.all())==bool(reward>0)==bool(e.check_success())
                    hist[j].append((s,p,z,digest(pics[j]),a[j],ids[j],h[j],l[j]))
                    if not z.all():again.append(j)
                live=again
                if not live:break
            for j,r in enumerate(batch):
                d={k:np.stack(b) for k,b in zip('states pre post im actions ids stats logits'.split(),zip(*hist[j]))}
                f=addr(r);tmp=f.with_suffix('.part.npz');assert not tmp.exists() and not f.exists()
                np.savez(tmp,**r,initial=sigs[j],u=u[j,:len(hist[j])],**d);tmp.replace(f)
                rows.append(inspect(r))
            save(table,rows);print('committed',len(rows),flush=True)
        finally:
            for e in es:e.close()
def audit(plan):
    rows=read(root/'episodes.csv');checks=[];pairs=[]
    assert len(rows)==len(plan)
    for i,r in enumerate(plan):
        a,b=inspect(r,True);checks.append(b)
        assert rows[i]=={k:str(v) for k,v in a.items()}
        if i%2:
            y=rows[i-1];x=rows[i]
            assert x['initial']==y['initial'] and x['noise']==y['noise'] and x['arm']=='teacher'
            pairs.append(dict(seed=x['seed'],rep=x['rep'],t=x['t'],changed=int(x['action']!=y['action']),teacher_H=x['H'],student_H=y['H'],**{k:int(x[k])-int(y[k]) for k in ('ok','target','retained','end')}))
    fixed(root/'checked.csv',checks);fixed(root/'pairs.csv',pairs)
    print('verified correction',len(pairs),sha(root/'pairs.csv'))
if __name__=='__main__':
    plan=build()
    if sys.argv[1:]==['--run']:run(plan)
    elif sys.argv[1:]==['--audit']:audit(plan)
