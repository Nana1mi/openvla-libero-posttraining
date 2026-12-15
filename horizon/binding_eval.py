"""Paired closed-loop basket continuations with old registered goals and independent rule checks."""
from binding_common import *
import time
def dst(r):return root/'raw'/('_'.join(r[k] for k in ('seed','mode','x'))+'.npz')
def inspect(r):
    f=dst(r);a=int(r['a']);target=int(r['target'])
    with np.load(f,allow_pickle=False) as z:
        assert all(str(z[k])==v for k,v in r.items())
        p=z['post'];c=z['hits'];n=len(p)
        assert p.shape==c.shape==(n,7) and 0<n<=limit and np.isin(p,[0,1]).all() and np.isin(c,[0,1]).all()
        assert str(z['imagesha'][0])==r['image'] and np.isfinite(z['states']).all()
        active=(p[:,a]==1)&(p.sum(1)==1)
        assert active[:-1].all() and (not active[-1] or n==limit)
        assert np.array_equal(z['u'],np.random.default_rng(int(r['noise'])).random((n,7)))
        cmd=commands(z['ids'],z['actions'])
        checks=fp32(z['logits'],z['ids'],z['u'],z['stats'])
        final=p[-1];count=int(final[a] and final.sum()==2)
        return dict(**r,prompt=hashlib.sha256(z['prompt'].tobytes()).hexdigest(),n=n,ok=int(count and final[target]),count=count,
            lost=int(not final[a]),timeout=int(active[-1]),end=''.join(map(str,final)),touch=int(c[:,target].any()),
            sha256=sha(f),cmd_error=cmd,**checks)
def validate(cases):
    table=root/'episodes.csv';rows=read(table) if table.exists() else []
    assert len(rows)<=len(cases) and len(rows)%(len(cases)//12)==0
    assert {dst(r) for r in rows}==set((root/'raw').iterdir())
    for r,e in zip(cases,rows):
        assert {k:str(v) for k,v in inspect(r).items()}==e
    assert len({(r['text'],r['prompt']) for r in rows})==len({r['text'] for r in rows})==len({r['prompt'] for r in rows})
    return rows
def run(cases):
    assert os.environ['CUDA_VISIBLE_DEVICES']==uuid
    from collect import OffScreenRenderEnv,reset,image,digest
    from online2_native import Logged
    rows=validate(cases);pi=Logged();size=len(cases)//12
    assert 6<=size<=8
    for off in range(len(rows),len(cases),size):
        batch=cases[off:off+size];a=int(batch[0]['a']);pi.ids=pi.prompt(batch[0]['text'])
        prompt=pi.ids.cpu().numpy();es=[];obs=[];hist=[[] for r in batch];begin=time.monotonic()
        u=np.stack([np.random.default_rng(int(r['noise'])).random((limit,7)) for r in batch])
        try:
            for r in batch:
                assert r['text']==batch[0]['text'] and r['a']==str(a)
                e=OffScreenRenderEnv(bddl_file_name=r['bddl'],camera_names=['agentview'],camera_widths=256,camera_heights=256,hard_reset=True)
                es.append(e);o,info=prefix(e,r,reset)
                assert all(r[k]==str(v) for k,v in info.items()) and digest(image(o))==r['image']
                obs.append(o)
            live=list(range(size))
            for t in range(limit):
                pics=[image(obs[i]) for i in live];act,ids,stats,_,_,logits=pi.act(pics,u[live,t])
                again=[]
                for j,i in enumerate(live):
                    e=es[i];st=e.get_sim_state().copy();g=e.robots[0].gripper.current_action.copy()
                    obs[i],reward,_,_=e.step(act[j].tolist());v=state(e)
                    assert bool(reward>0)==bool(e.check_success())==bool(v[a] and v[goal(a,0)])
                    hist[i].append((st,g,digest(pics[j]),v,contacts(e),act[j].copy(),ids[j].copy(),stats[j].copy(),logits[j].copy()))
                    if v[a] and v.sum()==1:again.append(i)
                live=again
                if t%64==0:print('step',off,t,round(time.monotonic()-begin,1),flush=True)
                if not live:break
            for i,r in enumerate(batch):
                z={k:np.stack(v) for k,v in zip('states grip imagesha post hits actions ids stats logits'.split(),zip(*hist[i]))}
                f=dst(r);tmp=f.with_suffix('.part.npz');assert not f.exists() and not tmp.exists()
                np.savez(tmp,**r,**z,prompt=prompt,u=u[i,:len(hist[i])]);tmp.replace(f)
                rows.append(inspect(r))
            save(root/'episodes.csv',rows);print('committed',len(rows),flush=True)
        finally:
            for e in es:e.close()
if __name__=='__main__':
    cases=read(root/'plan.csv')
    if sys.argv[1:]==['--run']:run(cases)
    else:assert sys.argv[1:]==['--audit']
    rows=validate(cases);assert len(rows)==len(cases)
    fixed(root/'checked.csv',rows)
    print('verified binding',len(rows),sha(root/'checked.csv'))
