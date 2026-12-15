import os,sys,time,json,subprocess
from pathlib import Path
base=Path('/opt/vla-runtime')
mode=sys.argv[1]
if len(sys.argv)==2 and mode not in ['init','fit','fit6']:
    t=time.monotonic()
    n=1 if mode=='smoke' else 6
    jobs=[subprocess.Popen([sys.executable,'-Bu',__file__,mode,str(i),str(n)]) for i in range(n)]
    codes=[p.wait() for p in jobs]
    print(mode,codes,time.monotonic()-t)
    sys.exit(int(any(codes)))
import runtime as rt
from runtime import torch,np,digest,prepare_canonical_observation
rt.SUITE='libero_10'
rt.BUDGET=450
K=8
task='put both the alphabet soup and the tomato sauce in the basket'
assert torch.cuda.device_count()==1 and '4090' in torch.cuda.get_device_name(0)
torch.manual_seed(773)
def save(file,obj):
    tmp=Path(file+'.tmp')
    tmp.write_text(json.dumps(obj,allow_nan=False))
    tmp.replace(file)
def emit(key,**kw): print(key,kw,flush=True)
def features(a):
    z=a.reshape(K,5,10,7).mean(2)
    v=np.concatenate([z.reshape(K,-1),a.std(1),np.abs(a-a.mean(0)).mean(1)],1)
    return np.clip((v-v.mean(0))/(v.std(0)+.08),-3,3).astype('float32')
def logp(x,w):return (x@w).log_softmax(-1)
def read(name):return json.loads(Path(name).read_text())
def weights(name):return torch.tensor(read('ck/'+name+'.json')['w'])
class Env(rt.Episode):
    def physical(self):
        pos=[self.sim.data.body_xpos[self.domain.obj_body_id[g[1]]].tolist() for g in self.goals]
        return dict(pred=[bool(self.domain._eval_predicate(g)) for g in self.goals],pos=pos,
                    ee=self.sim.data.site_xpos[self.robot.eef_site_id].tolist(),grip=self.sim.data.qpos[self.robot._ref_gripper_joint_pos_indexes].tolist())
@torch.no_grad()
def propose(inp,seed):
    pi.policy.reset()
    b=pi.preprocess(dict(inp))
    batch={k:v.expand(K,*v.shape[1:]).contiguous() for k,v in b.items() if torch.is_tensor(v)}
    noise=torch.randn((K,50,32),device='cuda',generator=torch.Generator(device='cuda').manual_seed(seed))
    a=pi.policy.predict_action_chunk(batch,noise=noise)
    out=e.env_post({'action':pi.postprocess(a.reshape(-1,7))})['action'].reshape(K,50,7).cpu().numpy()
    assert np.isfinite(out).all()
    return out
def dist(x,w):
    lp=logp(torch.tensor(x),w)
    return lp.exp().numpy(),float(-(lp.exp()*lp).sum())
def episode(arm,seed,rep,w):
    name=f'{arm}_{seed}_{rep}'
    if Path('data/'+name+'.json').exists():return
    t=time.monotonic()
    e.reset(seed)
    assert e.task_text==[task]
    initial=digest((e.sim.data.qpos.copy(),e.sim.data.qvel.copy()))
    frames=[e.physical()]; ch=[]; raw={}; actions=[]; states=[]
    while e.used<400 and not (e.success or e.terminated or e.truncated):
        j=e.used//50
        key=seed*10000+rep*100+j
        b=prepare_canonical_observation(e.obs);b['task']=[task];inp=e.env_pre(b)
        if j==0 and mode=='smoke': print(e.goals,[(k,getattr(v,'shape',None)) for k,v in inp.items()],frames[0],flush=True)
        for k,v in inp.items():
            if torch.is_tensor(v):
                raw[f'{j}_{k}']=(v*255).round().byte().numpy() if 'images' in k else v.numpy()
        start=time.monotonic();a=propose(inp,key);dt=time.monotonic()-start
        x=features(a);p,h=dist(x,w)
        if arm=='Teacher':
            from train import teach
            t1=time.monotonic();lp,_=teach(refs,name,frames[-1],a,torch.tensor(p).log())
            p=lp.exp().numpy();h=float(-(lp.exp()*lp).sum());dt+=time.monotonic()-t1
        u=float(np.random.default_rng(key+990000000).random())
        i=int(np.searchsorted(np.cumsum(p,dtype=float)/p.sum(dtype=float),u))
        raw[f'{j}_a']=a
        ch.append(dict(key=key,x=x.tolist(),p=p.tolist(),u=u,i=i,h=h,lp=float(np.log(p[i])),dt=dt))
        for act in a[i]:
            states.append(e.sim.get_state().flatten().copy());actions.append(act.copy())
            f=e.step(act.copy(),images=(e.used+1)%50==0); f['r']=e.reward;frames.append(f)
            if e.success or e.terminated or e.truncated:break
    raw.update(actions=np.asarray(actions),states=np.asarray(states))
    np.savez('raw/'+name+'.npz',**raw)
    row=dict(name=name,arm=arm,seed=seed,rep=rep,initial=initial,steps=e.used,ok=int(e.success),ch=ch,goals=e.goals,frames=frames,seconds=time.monotonic()-t)
    save('data/'+name+'.json',row)
    print(name,e.used,row['ok'],frames[-1]['pred'],round(row['seconds'],2),flush=True)
if mode in ['fit','fit6']:
    from train import fit
    fit('E0' if mode=='fit' else 'EM2');sys.exit()
pi=rt.FrozenPolicy(str(base/'checkpoint'),'cuda'); pi.policy.requires_grad_(False)
e=Env(0,pi,emit)
try:
    if mode=='init':
        from train import init
        init(e,propose,features,task)
    else:
        rank,n=map(int,sys.argv[2:])
        if mode=='smoke':jobs=[('smoke',81100,0)]
        elif mode=='collect':jobs=[('E0',81200+i,r) for r in range(8) for i in range(8)]
        elif mode=='warm':jobs=[('EM2',81200+i,r) for r in range(8) for i in range(8)]
        elif mode in ['eval','more']:
            from train import bank,getrows
            refs=bank(getrows('E0'))
            arms=['B0','E0','E1','E2','EM1','EM2','E6','Teacher','E3','Sonly','Fonly','E1_32','E2_32','E6_32'] if mode=='eval' else ['E0','E1','E2','E6']
            jobs=[(a,81400+i,0) for i in (range(24) if mode=='eval' else range(24,48)) for a in arms]
        else:raise ValueError(mode)
        for arm,s,r in jobs[rank::n]:episode(arm,s,r,torch.zeros(49) if arm in ['smoke','B0'] else weights('E0' if arm=='Teacher' else arm))
finally:e.env.close()
print('peakMiB',torch.cuda.max_memory_allocated()/2**20)
