"""Switch64 paired continuation. Log all action-token scores and physical state."""
from switch64_common import *
import time
def dst(r):return root/'raw'/(r['seed']+'_'+r['arm']+'.npz')
def inspect(r,twins):
    f=dst(r);b=twins[r['seed'],r['arm'][:2]]
    with np.load(f,allow_pickle=False) as a:
        assert all(str(a[k])==v for k,v in r.items())
        n=len(a['post']);p=a['post'].astype(int);c=a['contact'];g=int(r['goal']);pos=a['pos']
        assert 0<n<=192 and p.shape==c.shape==(n,2) and pos.shape==(n+1,2,3)
        assert np.array_equal(a['pre'][0],[int(r['phase']=='plate'),0]) and np.array_equal(a['pre'][1:],p[:-1])
        assert digest(a['states'][0])==b['branch'] and str(a['start'])==b['start']
        assert np.isfinite(pos).all() and np.isin(c,[0,1]).all() and np.isin(p,[0,1]).all()
        hit=p[:,1] if r['phase']=='plate' else p.any(1)
        assert not hit[:-1].any() and (hit[-1] or n==192)
        assert np.array_equal(a['u'],np.random.default_rng(int(r['noise'])).random((n,7)))
        assert a['ids'].shape==(n,7) and a['logits'].shape==(n,7,256)
        err=commands(a['ids'],a['actions']);aud=fp32(a['logits'],a['ids'],a['u'],a['stats'])
        ok=int(p[-1,g] and (r['phase']=='plate' or not p[-1,1-g]))
        return dict(**r,start=b['start'],image=str(a['imagesha'][0]),prompt=digest(a['prompt']),n=n,ok=ok,
            A=p[-1,0],B=p[-1,1],touchA=int(c[:,0].any()),touchB=int(c[:,1].any()),
            moveA=int((np.linalg.norm(pos[1:,0]-pos[0,0],axis=-1)>=.05).any()),
            moveB=int((np.linalg.norm(pos[1:,1]-pos[0,1],axis=-1)>=.05).any()),
            sha256=sha(f),cmd_error=err,**aud)
def validate(cases,twins):
    f=root/'episodes.csv';rows=read(f) if f.exists() else []
    assert len(rows)<=80 and len(rows)%8==0
    assert {dst(r) for r in rows}==set((root/'raw').iterdir())
    for r,e in zip(cases,rows):assert e=={k:str(v) for k,v in inspect(r,twins).items()}
    for r in rows:
        for a in rows:
            assert (r['text']==a['text'])==(r['prompt']==a['prompt'])
            if r['seed']==a['seed'] and r['arm'][:2]==a['arm'][:2]:assert r['start']==a['start'] and r['image']==a['image']
    return rows
def run(cases,twins):
    assert os.environ['CUDA_VISIBLE_DEVICES']==uuid
    from collect import OffScreenRenderEnv,reset,file,image
    from online2_native import Logged
    rows=validate(cases,twins);pi=Logged()
    for offset in range(len(rows),80,8):
        batch=cases[offset:offset+8];k=int(batch[0]['task'])
        pi.ids=pi.prompt(batch[0]['text']);prompt=pi.ids.cpu().numpy()
        es=[];obs=[];hist=[[] for r in batch];starts=[];clock=time.monotonic()
        u=np.stack([np.random.default_rng(int(r['noise'])).random((192,7)) for r in batch])
        try:
            for r in batch:
                assert r['text']==batch[0]['text']
                e=OffScreenRenderEnv(bddl_file_name=str(bddl(file.parent,k)),camera_names=['agentview'],camera_widths=256,camera_heights=256,hard_reset=True)
                es.append(e);o,b=prefix(e,r,reset)
                assert twins[r['seed'],r['arm'][:2]]=={k1:str(v) for k1,v in b.items()}
                obs.append(o);starts.append(b['start'])
            live=list(range(8))
            for t in range(192):
                pics=[image(obs[i]) for i in live];act,ids,stats,_,_,logits=pi.act(pics,u[live,t])
                again=[]
                for j,i in enumerate(live):
                    r=batch[i];e=es[i];st=e.get_sim_state().copy();p=predicates(e,k)
                    grip=e.robots[0].gripper.current_action.copy();z=coords(e)
                    obs[i],reward,_,_=e.step(act[j].tolist());v=predicates(e,k)
                    assert bool(v.all())==bool(reward>0)==bool(e.check_success())
                    hist[i].append((st,grip,digest(pics[j]),p,v,contact(e),z,act[j].copy(),ids[j].copy(),stats[j].copy(),logits[j].copy()))
                    if t<191 and not (v[1] if r['phase']=='plate' else v.any()):again.append(i)
                live=again
                if t%64==0:print('step',offset,t,round(time.monotonic()-clock,1),flush=True)
                if not live:break
            for i,r in enumerate(batch):
                z={k1:np.stack(v) for k1,v in zip('states grip imagesha pre post contact pos actions ids stats logits'.split(),zip(*hist[i]))}
                z['pos']=np.concatenate([z['pos'],coords(es[i])[None]])
                f=dst(r);tmp=f.with_suffix('.part.npz');assert not tmp.exists() and not f.exists()
                np.savez(tmp,**r,**z,start=starts[i],prompt=prompt,u=u[i,:len(hist[i])]);tmp.replace(f)
                rows.append(inspect(r,twins))
            save(root/'episodes.csv',rows);print('committed',len(rows),flush=True)
        finally:
            for e in es:e.close()
if __name__=='__main__':
    (root/'raw').mkdir(exist_ok=True)
    cases=plan();twins={(r['seed'],r['pair']):r for r in read(root/'twin.csv')}
    assert len(cases)==80 and len(twins)==48
    if sys.argv[1:]==['--run']:run(cases,twins)
    else:assert sys.argv[1:]==['--audit']
    rows=validate(cases,twins);assert len(rows)==80
    fixed(root/'checked_80.csv',rows)
    print('verified switch64',len(rows),sha(root/'checked_80.csv'))
