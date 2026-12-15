from collect import env, tasks, contact, frame, reset, digest, Native, torch, image, time, np
from optimize import arms, root, ck, write
import hashlib, csv

names=['base']+arms
cap=520
out=root/'test'
out.mkdir(exist_ok=True)

def evaluate(pi,es,k,seeds,weights):
    pi.ids=pi.prompt(tasks[k]); obs=[]; noise=[]; meta=[]; hist=[]
    start=time.monotonic()
    for s in seeds:
        signatures=set();u=np.random.default_rng(100*s).random((cap,7))
        for name in names:
            e=es[len(obs)];o=reset(e,s);obs.append(o);noise.append(u);hist.append([])
            sig=digest(e.get_sim_state(),o['agentview_image'],e.robots[0].gripper.current_action,e.env.sim.data.qacc_warmstart)
            signatures.add(sig);meta.append(dict(task=k,seed=s,arm=name,initial=sig,layout=digest(frame(e)[3:9])))
        assert len(signatures)==1
    assert len({m['layout'] for m in meta})==len(seeds)
    u=np.stack(noise);live=list(range(len(obs)));delta=weights.repeat(len(seeds),1,1)
    for t in range(cap):
        # Fixed batch shape. Completed slots are padded, with no simulator steps.
        pics=[image(o) for o in obs];acts,ids,stats,z,_=pi.act(pics,u[:,t],delta=delta);again=[]
        for i in live:
            e=es[i];state=e.get_sim_state().copy();c=contact(e);f=frame(e)
            obs[i],reward,_,_=e.step(acts[i].tolist());ok=int(e.check_success());assert ok==int(reward>0)
            hist[i].append((state,f,c,digest(pics[i]),ids[i],acts[i],stats[i],z[i],reward,frame(e)))
            if not ok and t+1<cap:
                again.append(i);continue
            m=meta[i];data={a:np.stack(b) for a,b in zip('states pre contact imagesha ids actions stats logits reward post'.split(),zip(*hist[i]))}
            path=out/f"{m['seed']}_{m['arm']}.npz"
            np.savez(path,**data,u=u[i,:t+1],ok=ok,initial=m['initial'])
            g=data['post'][:,-2:].sum(1);one=np.flatnonzero(g>=1)
            m.update(ok=ok,n=t+1,first=int(one[0]+1) if len(one) else -1,goals=int(g[-1]),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            hist[i]=None
        live=again
        if t%80==0:print('test',seeds,t,len(live),round(time.monotonic()-start,2))
        if not live:break
    print('finished',seeds,[m['ok'] for m in meta],round(time.monotonic()-start,2))
    return meta

if __name__=='__main__':
    pi=Native();weights=torch.stack([torch.zeros(256,4096)]+[torch.load(ck/f'{a}.pt',weights_only=True) for a in arms]).cuda()
    assert torch.isfinite(weights).all() and not weights.requires_grad
    print('PCSD minus ROAD norm',(weights[names.index('pcsd')]-weights[names.index('road')]).norm().item())
    results=root/'test.csv';rows=list(csv.DictReader(results.open())) if results.exists() else []
    for k in [0,1]:
        es=[]
        try:
            for offset in [0,2]:
                s=92500+100*k+offset;seeds=[s,s+1];done=[m for m in rows if int(m['seed']) in seeds]
                if done:
                    assert len(done)==2*len(names);continue
                while len(es)<2*len(names):es.append(env(k))
                rows.extend(evaluate(pi,es,k,seeds,weights));write('test.tmp',rows);(root/'test.tmp').replace(results)
        finally:
            for e in es:e.close()
    assert len(rows)==80 and len({m['layout'] for m in rows})==8
