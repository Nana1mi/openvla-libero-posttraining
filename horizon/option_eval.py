"""Paired full-episode online collection with CPU-only independent audit."""
from option_common import *
import time
def dst(r):return root/'raw'/(r['seed']+'_'+r['arm']+'.npz')
def inspect(r):
    f=dst(r)
    with np.load(f,allow_pickle=False) as z:
        assert all(str(z[k])==v for k,v in r.items())
        p=z['post'];n=len(p)
        assert p.shape==(n,7) and 0<n<=cap and np.isin(p,[0,1]).all()
        assert np.isfinite(z['states']).all() and len(z['states'])==len(z['imagesha'])==n
        assert (p[:-1].sum(1)<2).all() and (n==cap or p[-1].sum()>=2)
        assert np.array_equal(z['u'],np.random.default_rng(int(r['noise'])).random((n,7)))
        cmd=commands(z['ids'],z['actions']);checks=fp32(z['logits'],z['ids'],z['u'],z['stats'])
        ix=np.arange(0,n,8)
        assert np.array_equal(z['imagesha'][ix],[hashlib.sha256(x.tobytes()).hexdigest() for x in z['rgb']])
        end=''.join(map(str,p[-1]));choice={'1010000':'A','0101000':'B'}.get(end,'none')
        ok=int(choice!='none')
        return dict(**r,prompt=hashlib.sha256(z['prompt'].tobytes()).hexdigest(),image=str(z['imagesha'][0]),n=n,
           ok=ok,compliant=int(ok and (len(set(r['arm'])&set('AB'))==2 or r['arm'][0]==choice)),
           count=int(p[-1].sum()==2),end=end,choice=choice,sha256=sha(f),cmd_error=cmd,**checks)
def validate(cases):
    table=root/'episodes.csv';rows=read(table) if table.exists() else []
    assert len(rows)<=len(cases)==144 and len(rows)%12==0
    assert {dst(r) for r in rows}==set((root/'raw').iterdir())
    seen={}
    for r,e in zip(cases,rows):
        assert {k:str(v) for k,v in inspect(r).items()}==e
        assert seen.setdefault(r['seed'],e['image'])==e['image']
    assert len({(r['text'],r['prompt']) for r in rows})==len({r['text'] for r in rows})==len({r['prompt'] for r in rows})
    return rows
def run(cases):
    assert os.environ['CUDA_VISIBLE_DEVICES']==uuid
    from collect import OffScreenRenderEnv,reset,image,digest
    from online2_native import Logged
    rows=validate(cases);pi=Logged();size=12
    for off in range(len(rows),len(cases),size):
        batch=cases[off:off+size];pi.ids=pi.prompt(batch[0]['text'])
        assert batch[0]['text']==text(batch[0]['arm'])
        prompt=pi.ids.cpu().numpy();es=[];obs=[];hist=[[] for r in batch];rgbs=[[] for r in batch];begin=time.monotonic()
        u=np.stack([np.random.default_rng(int(r['noise'])).random((cap,7)) for r in batch])
        try:
            for r in batch:
                assert r['arm']==batch[0]['arm'] and sha(Path(r['bddl']))==r['spec']
                e=OffScreenRenderEnv(bddl_file_name=r['bddl'],camera_names=['agentview'],camera_widths=256,camera_heights=256,hard_reset=True)
                es.append(e);o=reset(e,int(r['seed']))
                assert sig(e)==r['start'] and not state(e).any()
                assert np.array_equal(coords(e),[float(r['f'+str(j)]) for j in range(8)])
                obs.append(o)
            live=list(range(size))
            for t in range(cap):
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
                np.savez(tmp,**r,**z,rgb=np.stack(rgbs[i]),prompt=prompt,u=u[i,:len(hist[i])]);tmp.replace(f)
                rows.append(inspect(r))
            save(root/'episodes.csv',rows);print('committed',len(rows),flush=True)
        finally:
            for e in es:e.close()
if __name__=='__main__':
    cases=read(root/'plan.csv')
    if sys.argv[1:]==['--run']:run(cases)
    elif sys.argv[1:]==['--audit']:
        rows=validate(cases);assert len(rows)==144
        fixed(root/'checked.csv',rows)
        print('verified option',len(rows),sha(root/'checked.csv'))
    else:raise ValueError(sys.argv)
