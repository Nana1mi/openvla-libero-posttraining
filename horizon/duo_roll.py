"""On-policy rollouts. Stage is marked checked only by independent CPU replay of logged draws."""
from duo_fit import *
import subprocess

def spec(tag):
    rows=read(root/'plan.csv')
    if tag[0]=='p':
        r=int(tag[1]);a=tag[2]
        assert (r==1 and a in 'ABS') or (r==2 and a in names)
        return ([q for q in rows if int(q['round'])==r],a if r==1 else a+'1',8)
    assert tag.startswith('eval_')
    return [q for q in rows if q['stage']=='eval'],tag[5:],12

def inspect(path,row,label,policy,w):
    with np.load(path,allow_pickle=False) as z:
        assert all(str(z[k])==v for k,v in row.items())
        assert str(z['label'])==label and str(z['policy'])==policy
        n=len(z['ids']);ok=int(z['ok']);post=z['post'];pre=z['pre']
        assert 0<n<=cap and (ok or n==cap) and ok==int(post[-1].all())==int(z['reward'][-1]>0)
        assert not post[:-1].all(1).any() and not pre[0].any() and np.array_equal(pre[1:],post[:-1])
        assert (z['reward'][:-1]<=0).all() and post.shape==pre.shape==(n,2)
        assert np.array_equal(z['u'],np.random.default_rng(int(row['noise'])).random((n,7)))
        assert z['hidden'].shape==(n,7,4096) and z['logits'].shape==z['old'].shape==(n,7,256)
        assert np.isfinite(z['states']).all() and len(z['states'])==n
        ix=np.arange(0,n,1 if row['stage']=='pool' else 8)
        assert np.array_equal(z['imagesha'][ix],[hashlib.sha256(a.tobytes()).hexdigest() for a in z['rgb']])
        rec=torch.from_numpy(z['logits']).reshape(-1,256)+torch.from_numpy(z['hidden']).float().reshape(-1,4096)@w.T
        old=torch.from_numpy(z['old']).reshape(-1,256)
        err=float((rec-old).abs().max());assert err<1e-4,err
        a=torch.from_numpy(z['logits']).reshape(-1,256).log_softmax(-1)
        b=old.log_softmax(-1)
        H=float(-(b.exp()*b).sum(-1).mean())
        kl=float((a.exp()*(a-b)).sum(-1).mean())
        assert math.isfinite(kl) and kl>=-1e-6
        return dict(**row,label=label,policy=policy,initial=str(z['start']),image=str(z['imagesha'][0]),n=n,ok=ok,file=str(path),
           sha256=sha(path),reconstruction=err,cmd_error=commands(z['ids'],z['actions']),H=H,kl=kl,
           **fp32(z['old'],z['ids'],z['u'],z['stats']))

def audit(tag,blind=False):
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
    torch.set_num_threads(1)
    plan,label,batch=spec(tag);folder=root/tag
    st=load_state(label);policy=sha(checkpoint(label));rows=[];seen={}
    for off in range(0,len(plan),batch):
        block=folder/('block%02d'%off)
        if blind and not block.exists():break
        files=[block/(r['seed']+'_'+r['rep']+'.npz') for r in plan[off:off+batch]]
        assert set(block.glob('*.npz'))==set(files)
        for f,r in zip(files,plan[off:off+batch]):
            q=inspect(f,r,label,policy,st['delta'])
            assert seen.setdefault(r['seed'],q['image'])==q['image']
            rows.append(q)
    assert len(seen)==len({q['start'] for q in rows})
    if blind:
        print('blind verified',tag,len(rows),sum(q['boundary'] for q in rows));return
    assert len(rows)==len(plan)
    fixed(folder/'episodes.csv',rows)
    fixed(folder/'checked.csv',rows)
    print('verified draws',tag,len(rows),'boundaries',sum(q['boundary'] for q in rows))

def roll(pi,tag):
    assert os.environ['CUDA_VISIBLE_DEVICES']==uuid
    from collect import OffScreenRenderEnv,reset,image,digest
    plan,label,batch=spec(tag);folder=root/tag;folder.mkdir(exist_ok=True)
    if (folder/'checked.csv').exists():
        assert read(folder/'checked.csv')==read(folder/'episodes.csv') and len(read(folder/'checked.csv'))==len(plan)
        assert all(q['policy']==sha(checkpoint(label)) for q in read(folder/'checked.csv'))
        return
    st=load_state(label);policy=sha(checkpoint(label))
    delta=st['delta'].cuda().repeat(batch,1,1)
    pi.ids=pi.prompt(task);stride=1 if tag.startswith('p') else 8
    for off in range(0,len(plan),batch):
        block=folder/('block%02d'%off)
        if block.exists():continue
        tmp=folder/('block%02d.partial'%off);tmp.mkdir()
        group_rows=plan[off:off+batch];t0=time.monotonic();es=[];obs=[];hist=[[] for r in group_rows]
        noise=np.stack([np.random.default_rng(int(r['noise'])).random((cap,7)) for r in group_rows])
        assert len(group_rows)==batch
        try:
            for r in group_rows:
                assert sha(Path(r['bddl']))==r['spec']
                e=OffScreenRenderEnv(bddl_file_name=r['bddl'],camera_names=['agentview'],camera_widths=256,camera_heights=256,hard_reset=True)
                es.append(e);obs.append(reset(e,int(r['seed'])))
                assert sig(e)==r['start'] and not state(e).any()
            live=list(range(batch))
            for t in range(cap):
                pics=[image(obs[i]) for i in live]
                act,ids,stats,old,h,z=pi.act(pics,noise[live,t],delta=delta[:len(live)])
                again=[]
                for j,i in enumerate(live):
                    r=group_rows[i];e=es[i];pre=goals(e);s=e.get_sim_state().copy()
                    g=e.robots[0].gripper.current_action.copy()
                    obs[i],reward,_,_=e.step(act[j].tolist());post=goals(e);ok=int(e.check_success())
                    assert ok==int(reward>0)==int(post.all())
                    hist[i].append((s,g,pre,post,digest(pics[j]),act[j].copy(),ids[j].copy(),stats[j].copy(),
                        z[j].copy(),old[j].copy(),reward,h[j].copy(),pics[j].copy() if t%stride==0 else None))
                    if not ok and t+1<cap:again.append(i);continue
                    keys='states grip pre post imagesha actions ids stats logits old reward hidden rgb'.split()
                    data={k:np.stack(v[::stride] if k=='rgb' else v) for k,v in zip(keys,zip(*hist[i]))}
                    f=tmp/(r['seed']+'_'+r['rep']+'.npz')
                    np.savez(f,**r,**data,label=label,policy=policy,ok=ok,u=noise[i,:t+1])
                    hist[i]=None
                live=again
                if t%100==0:print('roll',tag,off,t,round(time.monotonic()-t0,1),flush=True)
                if not live:break
            assert len(list(tmp.glob('*.npz')))==batch
            fixed(tmp/'timing.csv',[dict(tag=tag,off=off,policy=policy,seconds=time.monotonic()-t0)])
            tmp.rename(block)
            print('committed',tag,off+batch,flush=True)
        finally:
            for e in es:e.close()
    cpu([str(Path(__file__)),'--audit',tag])

def cpu(args):
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='-1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    subprocess.run([sys.executable,'-Bu']+args,env=env,check=True)

def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']==uuid
    from online2_native import Logged
    pi=Logged()
    warm(pi)
    cpu(['horizon/duo_check.py','--init'])
    for a in 'ABS':roll(pi,'eval_'+a)
    cpu(['horizon/duo_check.py','--round','0'])
    for a in 'AB':roll(pi,'p1'+a)
    cpu(['horizon/duo_gate.py'])
    if read(root/'support.csv')[0]['continue_training']=='0':
        print('closed no all-failure pair in either arm',flush=True)
        return
    for r in [1,2]:
        for a in 'FEGDC':
            roll(pi,poolname(a,r))
            online(pi,a,r)
        for a in 'FEDGC':roll(pi,'eval_'+a+str(r))
        cpu(['horizon/duo_check.py','--round',str(r)])
        cpu(['horizon/duo_mechanism.py',str(r)])
        cpu(['horizon/duo_order.py',str(r)])
    print('verified all training and evaluation stages',flush=True)

if __name__=='__main__':
    if sys.argv[1:]==['--run']:main()
    elif len(sys.argv)==3 and sys.argv[1] in ('--audit','--blind'):audit(sys.argv[2],sys.argv[1]=='--blind')
    else:raise ValueError(sys.argv)
