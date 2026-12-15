from pilot import Native,OffScreenRenderEnv,reset,file,frame,image,time,np,Path,hashlib
from policy import decode,lo,hi,torch,task
import csv,sys

root=Path('teacher')
raw=root/'raw';raw.mkdir(exist_ok=True)
tasks=[task,'put both the alphabet soup and the cream cheese box in the basket','put both the cream cheese box and the butter in the basket']

def env(k=0):
    path,=file.parent.glob('*_'+tasks[k].replace(' ','_')+'.bddl')
    return OffScreenRenderEnv(bddl_file_name=str(path),camera_names=['agentview'],camera_widths=256,camera_heights=256,hard_reset=True)

def contact(e):
    d=e.env
    return np.array([int(d.check_contact(d.robots[0].gripper.contact_geoms,d.objects_dict[g[1]].contact_geoms)) for g in d.parsed_problem['goal_state']])

def digest(*xs):return hashlib.sha256(b''.join(x.tobytes() for x in xs)).hexdigest()

def save(name,rows):
    p=root/name
    with p.with_suffix('.tmp').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    p.with_suffix('.tmp').replace(p)

def run(pi,k,n=12,cap=520):
    es=[];start=time.monotonic();seeds=np.arange(91200+100*k,91200+100*k+n)
    pi.ids=pi.prompt(tasks[k]);obs=[];hist=[[] for _ in seeds];live=list(range(n))
    try:
        for seed in seeds:
            es.append(env(k));obs.append(reset(es[-1],int(seed)))
            if len(es)==1:print('task',tasks[k],es[0].env.parsed_problem['goal_state'],contact(es[0]))
        assert len({digest(frame(e)[3:9]) for e in es})==n
        noise=np.stack([np.random.default_rng(31*s).random((cap,7)) for s in seeds])
        for t in range(cap):
            pics=[image(obs[i]) for i in live];a,ids,h,z,_=pi.act(pics,noise[live,t]);again=[]
            for j,i in enumerate(live):
                e=es[i];s=e.get_sim_state().copy();f=frame(e);c=contact(e);g=e.robots[0].gripper.current_action.copy()
                obs[i],r,_,_=e.step(a[j].tolist());ok=int(e.check_success());assert ok==int(r>0)
                hist[i].append((s,f,c,g,a[j],ids[j],h[j],z[j].astype('f'),r,frame(e),digest(pics[j])))
                if ok or t==cap-1:
                    data={key:np.stack(v) for key,v in zip('states pre contact grip actions ids stats logits reward post imagesha'.split(),zip(*hist[i]))}
                    np.savez(raw/f'b{seeds[i]}.npz',**data,task=k,success=ok,u=noise[i,:t+1])
                else:again.append(i)
            live=again
            if t%50==0:print(k,t,len(live),round(time.monotonic()-start,2))
            if not live:break
        print('finished',k,[len(x) for x in hist],sum(x[-1][8]>0 for x in hist))
    finally:
        for e in es:e.close()

if __name__=='__main__':
    pi=Native();assert not any(p.requires_grad for p in pi.model.parameters())
    print('open rows',np.where(decode(np.tile(np.arange(lo,hi)[:,None],(1,7)),pi.stats)[:,6]>.5)[0])
    for k in map(int,sys.argv[1:]):
        assert not list(raw.glob(f'b{912+k}??.npz'))
        run(pi,k)
