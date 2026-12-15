"""Prefix fixed before answer. Full actions and logits saved for each revealed goal."""
from ready_data import *
import time

def dst(r):
    return root/'raw'/(r['seed']+'_'+r['mode']+r['goal']+'.npz')

def inspect(r,templates):
    f=dst(r)
    with np.load(f,allow_pickle=False) as z:
        assert all(str(z[k])==v for k,v in r.items())
        a=z['trace'];p=z['post'];n=len(p)
        assert a.shape==(h,14) and np.isin(a,[0,1]).all()
        assert np.array_equal(templates[r['mode']],z['prefix'])
        assert hashlib.sha256(a.tobytes()).hexdigest()==r['witness']
        assert p.shape==(n,7) and 0<n<=limit and np.isin(p,[0,1]).all()
        assert np.isfinite(z['states']).all() and len(z['states'])==len(z['imagesha'])==n
        assert (p[:-1].sum(1)<2).all() and (n==limit or p[-1].sum()>=2)
        assert np.array_equal(z['u'],np.random.default_rng(int(r['noise'])).random((n,7)))
        assert len(z['ids'])==len(z['logits'])==len(z['actions'])==n
        cmd=commands(z['ids'],z['actions']);checks=fp32(z['logits'],z['ids'],z['u'],z['stats'])
        ix=np.arange(0,n,8)
        assert np.array_equal(z['imagesha'][ix],[hashlib.sha256(x.tobytes()).hexdigest() for x in z['rgb']])
        end=''.join(map(str,p[-1]))
        valid=int(not a.any())
        exact=int(end=={'A':'1010000','B':'0101000'}[r['goal']])
        return dict(**r,prompt=hashlib.sha256(z['prompt'].tobytes()).hexdigest(),image=str(z['imagesha'][0]),
            n=n,ok=exact*valid,exact=exact,valid=valid,end=end,sha256=sha(f),cmd_error=cmd,**checks)

def validate(cases,templates,strict=True):
    f=root/'episodes.csv';rows=read(f) if f.exists() else []
    assert len(rows)<=len(cases)==192 and len(rows)%12==0
    if strict:assert {dst(r) for r in rows}==set((root/'raw').iterdir())
    seen={};prompts={}
    for r,e in zip(cases,rows):
        assert {k:str(v) for k,v in inspect(r,templates).items()}==e
        key=(r['seed'],r['mode'])
        assert seen.setdefault(key,e['image'])==e['image']
        assert prompts.setdefault(r['goal'],e['prompt'])==e['prompt']
    assert len(set(prompts.values()))==len(prompts)
    return rows

def run(cases,templates):
    assert os.environ['CUDA_VISIBLE_DEVICES']==uuid
    from collect import OffScreenRenderEnv,reset,image,digest
    from online2_native import Logged
    rows=validate(cases,templates);pi=Logged();size=12
    for off in range(len(rows),len(cases),size):
        batch=cases[off:off+size]
        pi.ids=pi.prompt(batch[0]['text']);prompt=pi.ids.cpu().numpy()
        es=[];obs=[];traces=[];hist=[[] for r in batch];rgbs=[[] for r in batch];begin=time.monotonic()
        u=np.stack([np.random.default_rng(int(r['noise'])).random((limit,7)) for r in batch])
        try:
            for r in batch:
                assert r['text']==batch[0]['text']==text(r['goal']+'0') and sha(Path(r['bddl']))==r['spec']
                e=OffScreenRenderEnv(bddl_file_name=r['bddl'],camera_names=['agentview'],camera_widths=256,camera_heights=256,hard_reset=True)
                es.append(e);reset(e,int(r['seed']))
                assert sig(e)==r['start'] and not state(e).any()
                o,a=execute(e,templates[r['mode']])
                assert sig(e)==r['branch'] and hashlib.sha256(a.tobytes()).hexdigest()==r['witness']
                obs.append(o);traces.append(a)
            live=list(range(size))
            for t in range(limit):
                pics=[image(obs[i]) for i in live];act,ids,stats,_,_,logits=pi.act(pics,u[live,t])
                again=[]
                for j,i in enumerate(live):
                    e=es[i];st=e.get_sim_state().copy();g=e.robots[0].gripper.current_action.copy()
                    if t%8==0:rgbs[i].append(pics[j].copy())
                    obs[i],reward,_,_=e.step(act[j].tolist());v=state(e)
                    assert bool(reward>0)==bool(e.check_success())==bool(v[0] and v[2])
                    hist[i].append((st,g,digest(pics[j]),v,act[j].copy(),ids[j].copy(),stats[j].copy(),logits[j].copy()))
                    if v.sum()<2:again.append(i)
                live=again
                if t%80==0:print('step',off,t,round(time.monotonic()-begin,1),flush=True)
                if not live:break
            for i,r in enumerate(batch):
                z={k:np.stack(v) for k,v in zip('states grip imagesha post actions ids stats logits'.split(),zip(*hist[i]))}
                f=dst(r);tmp=f.with_suffix('.part.npz');assert not f.exists() and not tmp.exists()
                np.savez(tmp,**r,**z,rgb=np.stack(rgbs[i]),prompt=prompt,u=u[i,:len(hist[i])],
                         prefix=templates[r['mode']],trace=traces[i]);tmp.replace(f)
                rows.append(inspect(r,templates))
            save(root/'episodes.csv',rows);print('committed',len(rows),flush=True)
        finally:
            for e in es:e.close()

if __name__=='__main__':
    cases=read(root/'plan.csv');templates=load()
    if sys.argv[1:]==['--run']:run(cases,templates)
    elif sys.argv[1:] in (['--audit'],['--blind']):
        assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
        blind=sys.argv[1]=='--blind'
        rows=validate(cases,templates,not blind)
        assert len(rows)==192 or (blind and rows)
        fixed(root/('checked_'+str(len(rows))+'.csv' if blind else 'checked.csv'),rows)
        print('verified ready',len(rows),'boundaries',sum(int(r['boundary']) for r in rows))
