"""Recheck every held-out gripper token flagged for a rounding or sign ambiguity.
No new seeds, controls, training, or alternative outcomes."""
from pathlib import Path
import os,sys,numpy as np
from original_grip_audit import check,root as ev
from original_pool import uuid,tasks,bddl,fixed,sha,read
root=Path('horizon/original_precision')
def select(n):
    eps=read(ev/('episodes.csv' if n==192 else f'episodes_{n}.csv'))
    flags=read(ev/f'grip_{n}.csv')
    assert len(flags)==len(eps)==n
    jobs=[]
    for i,(r,a) in enumerate(zip(eps,flags)):
        assert a['sha256']==r['sha256'] and int(a['row'])==i
        times=sorted(set(map(int,(a['miss_times']+' '+a['ambiguous_times']).split())))
        for t in times:
            assert t<int(r['n'])
            jobs.append(dict(row=i,task=r['task'],seed=r['seed'],arm=r['arm'],t=t,sha256=r['sha256']))
    assert jobs and len(jobs)<=96
    return jobs
def prepare():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
    root.mkdir(exist_ok=True)
    check(192);jobs=select(192)
    fixed(root/'plan.csv',jobs)
    inputs=[ev/p for p in ('episodes.csv','source.csv','grip_192.csv','checked_192.csv')]+[Path(p) for p in (
      'native/policy.py','native/pilot.py','horizon/original_fit/updates.csv','horizon/original_grip_audit.py',
      'horizon/original_precision.py','horizon/queue_precision.sh','horizon/start_precision.sh','horizon/original_precision.md')]
    fixed(root/'source.csv',[dict(path=str(f),sha256=sha(f)) for f in inputs])
    print('planned precision checks',len(jobs))
def verify_sources():
    for f in (ev/'source.csv',root/'source.csv',Path('horizon/original_pool/source.csv')):
        for r in read(f):assert sha(Path(r['path']))==r['sha256']
    jobs=read(root/'plan.csv')
    assert jobs==[{k:str(v) for k,v in r.items()} for r in select(192)]
    return jobs
def run():
    assert os.environ['CUDA_VISIBLE_DEVICES']==uuid
    jobs=verify_sources()
    from collect import Native,OffScreenRenderEnv,file,reset,digest,image,torch,lo,hi
    pi=Native()
    w={'base':torch.zeros(256,4096)}
    for r in read(Path('horizon/original_fit/updates.csv')):
        f=Path(r['path']);assert sha(f)==r['sha256']
        w[r['arm']]=torch.load(f,map_location='cpu',weights_only=True)['delta']
    assert list(w)==['base','sft','grpo','sdpo','route','srpo']
    delta=torch.stack(list(w.values())).cuda().repeat(4,1,1)
    for idx in sorted(set(map(lambda r:int(r['row']),jobs))):
        subset=[r for r in jobs if int(r['row'])==idx]
        row=subset[0];k=int(row['task']);seed=int(row['seed']);slot=idx%24
        assert list(w)[slot%6]==row['arm']
        raw=ev/'raw'/f"{seed}_{row['arm']}.npz";assert sha(raw)==row['sha256']
        times=[int(r['t']) for r in subset]
        if all((root/f'{idx}_{t}.npz').exists() for t in times):continue
        pi.ids=pi.prompt(tasks[k][1])
        e=OffScreenRenderEnv(bddl_file_name=str(bddl(file.parent,k)),camera_names=['agentview'],camera_widths=256,camera_heights=256,hard_reset=True)
        try:
            obs=reset(e,seed)
            with np.load(raw,allow_pickle=False) as a:
                actions,states,imgs,u=a['actions'],a['states'],a['imagesha'],a['u']
                for t in range(max(times)+1):
                    assert np.array_equal(e.get_sim_state(),states[t])
                    if t in times:
                        dst=root/f'{idx}_{t}.npz'
                        pic=image(obs);assert digest(pic)==imgs[t]
                        if not dst.exists():
                            # Preserve actual batch shape, original row position and noise. Other rows are independent.
                            aa,ids,stats,logits,h=pi.act([pic]*24,np.stack([u[t]]*24),delta=delta)
                            with torch.inference_mode():
                                z=torch.as_tensor(h[:,6],device='cuda',dtype=torch.bfloat16)
                                values=pi.lm.lm_head(z).float()[:,lo:hi]
                                values+=torch.bmm(delta,z.float().unsqueeze(2)).squeeze(2)
                                lp=values.log_softmax(-1)
                                cdf=lp.exp().cumsum(-1)
                                fp32=values[slot].cpu().numpy()
                                draw=cdf[slot].cpu().numpy()
                            tmp=dst.with_suffix('.part.npz')
                            assert not tmp.exists()
                            np.savez(tmp,image=digest(pic),action=aa[slot],ids=ids[slot],stats=stats[slot],
                                     logits=logits[slot],fp32=fp32,cdf=draw,u=u[t],row=idx,t=t,replayed=t+10)
                            tmp.replace(dst)
                    if t<max(times):obs,*_=e.step(actions[t].tolist())
            print('verified state and image',idx,len(times),flush=True)
        finally:e.close()
def audit():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
    jobs=verify_sources();result=[]
    for r in jobs:
        i=int(r['row']);t=int(r['t']);dst=root/f'{i}_{t}.npz'
        raw=ev/'raw'/(r['seed']+'_'+r['arm']+'.npz')
        assert sha(raw)==r['sha256']
        with np.load(dst,allow_pickle=False) as z,np.load(raw,allow_pickle=False) as x:
            assert int(z['row'])==i and int(z['t'])==t and str(z['image'])==x['imagesha'][t]
            for key,orig in (('u','u'),('ids','ids'),('action','actions'),('logits','logits')):
                np.testing.assert_array_equal(z[key],x[orig][t])
            np.testing.assert_allclose(z['stats'],x['stats'][t],rtol=1.e-6,atol=1.e-6)
            np.testing.assert_array_equal(z['fp32'].astype(np.float16),z['logits'][6])
            v=z['fp32'].astype(float);p=np.exp(v-v.max());p/=p.sum()
            np.testing.assert_allclose(z['cdf'],p.cumsum(),atol=2e-6,rtol=0)
            u=float(np.float32(z['u'][6]));id7=int(z['ids'][6])-31744
            assert min(255,int((z['cdf']<u).sum()))==id7
            assert z['action'][6]==(-1 if id7<65 else 1)
            result.append(dict(**r,file=dst.name,proof=sha(dst),id7=id7,cmd=int(z['action'][6]),u=u,cdf64=float(z['cdf'][64]),
                               fp32_gap=float(abs(z['cdf'][64]-u)),stats_error=float(abs(z['stats']-x['stats'][t]).max())))
    fixed(root/'verified.csv',result)
    print('verified full precision',len(result),'replay controls including reset',sum(10+max(int(r['t']) for r in jobs if r['row']==i) for i in {r['row'] for r in jobs}))
if __name__=='__main__':
    if sys.argv[1:]==['--test']:print('blind flags',len(select(144)))
    else:{'--prepare':prepare,'--run':run,'--audit':audit}[sys.argv[1]]()
