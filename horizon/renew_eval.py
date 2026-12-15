"""New layouts only. Paired randomness. Audit per task and score once all 72 pass."""
from renew_data import *
import itertools,time,math
base=root;root=ev
def prepare():
    fixed(root/'plan.csv',plan())
    files=[base/'fits.csv',base/'updates.csv',base/'selection.csv',base/'cross.csv',root/'plan.csv',base.parent/'renew_inputs.sha256',base/'parent.csv',base.parent/'retry/fresh.pt',base/'checked.csv']
    for r in read(base/'fits.csv'):
        f=base/(r['arm']+'.pt');assert sha(f)==r['sha256'];files.append(f)
    fixed(root/'source.csv',[dict(file=str(f),sha256=sha(f)) for f in files])
def path(r):return root/'raw'/(r['seed']+'_'+r['arm']+'.npz')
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
        return a,dict(seed=r['seed'],arm=r['arm'],sha256=a['sha256'],cmd_error=commands(z['ids'],z['actions']),**fp32(z['logits'],z['ids'],z['u'],z['stats']))
def run():
    from renew_fit import install
    assert os.environ['CUDA_VISIBLE_DEVICES']==uuid
    from online2_native import Logged as Native
    from collect import file,reset,image,OffScreenRenderEnv,digest
    table=root/'episodes.csv';rows=read(table) if table.exists() else [];todo=plan()
    assert len(rows)%12==0 and len(rows)<=72 and set((root/'raw').iterdir())=={path(r) for r in rows}
    for r,a in zip(rows,todo):assert r=={k:str(v) for k,v in inspect(a).items()}
    upto=72
    if len(rows)>=upto:return
    pi=Native()
    for off in range(len(rows),upto,12):
        batch=todo[off:off+12];k=int(batch[0]['task']);pi.ids=pi.prompt(tasks[k][1])
        ad=install(pi,batch[0]['arm'])
        es=[];obs=[];sig=[];hist=[[] for _ in batch];start=time.monotonic()
        u=np.stack([np.random.default_rng(int(r['noise'])).random((cap,7)) for r in batch])
        try:
            for j,r in enumerate(batch):
                assert r['arm']==batch[0]['arm'] and int(r['task'])==k
                e=OffScreenRenderEnv(bddl_file_name=str(bddl(file.parent,k)),camera_names=['agentview'],camera_widths=256,camera_heights=256,hard_reset=True)
                es.append(e);o=reset(e,int(r['seed']));obs.append(o)
                sig.append(digest(e.get_sim_state(),o['agentview_image'],e.robots[0].gripper.current_action,e.env.sim.data.qacc_warmstart))
                assert not predicates(e,k).all()
            assert len(set(sig))==12
            live=list(range(12))
            for t in range(cap):
                imgs=[image(o) for o in obs];a,ids,stats,logits,_,_=pi.act(imgs,u[:,t]);again=[]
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
            if ad is not None:ad.remove()
def audit(partial):
    rows=read(root/'episodes.csv');n=len(rows)
    assert n%12==0 and 0<n<=72 and (partial or n==72)
    seen={};checked=[];train={r['initial'] for r in source()}
    for r,t in zip(rows,plan()):
        v,c=inspect(t,True)
        assert {k:str(a) for k,a in v.items()}==r and r['initial'] not in train
        assert seen.setdefault(r['seed'],(r['initial'],r['image']))==(r['initial'],r['image'])
        checked.append(c)
    assert len(set(seen.values()))==len(seen)==min(n,24)
    from retry_data import source as previous
    assert not {v[0] for v in seen.values()} & {r['initial'] for r in previous()+read(base.parent/'retry/eval/episodes.csv')}
    fixed(root/f'checked_{n}.csv',checked)
    if partial:print('verified partial',n);return
    assert set((root/'raw').iterdir())=={path(r) for r in rows}
    summary=[];pairs=[]
    for g in ['all']:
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
    print('verified 72 held-out',sha(root/'episodes.csv'))
if __name__=='__main__':
    prepare()
    if sys.argv[1:]==['--run']:run()
    elif sys.argv[1]=='--audit':audit('--partial' in sys.argv)
    else:raise ValueError(sys.argv)
