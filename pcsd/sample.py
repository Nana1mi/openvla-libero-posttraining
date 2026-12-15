from collect import env,tasks,contact,frame,reset,digest,Native,torch,image,time,np,Path
from branches import load,rel
from fit import predict,prompts
import csv
import sys
segment='segment' in sys.argv
root=Path('pcsd');raw=root/'raw';ck=root/'ck'
seeds=[[91203,91204,91206,91207],[91300,91301,91302,91304]]
if segment:
    root=root/'segment';raw=root/'raw';raw.mkdir(exist_ok=True,parents=True);(root/'ck').mkdir(exist_ok=True)
    seeds=[[91200,91201,91202,91205],[91303,91305,91306,91307]]
objects=[['alphabet soup','tomato sauce'],['alphabet soup','cream cheese box']]
cap=110

def write(name,rows):
    with (root/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)

def point(seed,late):
    with np.load(f'teacher/raw/b{seed}.npz') as x:
        f=x['pre'];one=np.flatnonzero(f[:,-2:].sum(1)==1)
        near=[t for t in one if np.linalg.norm(rel(f[t],f[t,-2:].argmin()))<.105]
        t=near[0]
        if segment:
            t=t+(15 if late else 6)
            assert t in one
            return dict(s=x['states'][t],g=x['grip'][t],seed=seed,t=t,target=int(f[t,-2:].argmin()),phase=int(late))
        if late:
            c=x['contact'];target=f[t,-2:].argmin()
            t=next((u for u in near if u<t+26 and c[u,target]),t+15)
        assert f[t,-2:].sum()==1
        return dict(s=x['states'][t],g=x['grip'][t],seed=seed,t=t,target=int(f[t,-2:].argmin()),phase=int(late))

def teacher(pi,k,target,rgb,ids):
    result=[]
    for j in (target,1-target):
        prompts.append(tasks[k]+'; next put the '+objects[k][int(j)]+' in the basket')
        result.append(predict(pi,rgb,ids,-1));prompts.pop()
    return result

def roll(pi,es,k,group):
    pi.ids=pi.prompt(tasks[k]);start=time.monotonic();bs=[];obs=[];noise=[];hist=[]
    for seed,late in group:
        b=point(seed,late);sigs=set();us=np.random.default_rng(100000+seed).random((2,cap,7));length=16 if segment else 1;first=np.random.default_rng(200000+seed).random((3,length,7))
        for j in range(6):
            o,sig=load(es[len(obs)],b);sigs.add(sig);obs.append(o);u=us[j%2].copy();u[:length]=first[j//2];noise.append(u);hist.append([]);bs.append(b)
        assert len(sigs)==1;b['sig']=sig
        print('anchor',seed,b['t'],b['phase'],b['target'],sig)
    u=np.stack(noise);live=list(range(len(obs)))
    for t in range(cap):
        pics=[image(obs[i]) for i in live];a,ids,_,logits,hid=pi.act(pics,u[live,t]);again=[]
        if t<length:np.testing.assert_array_equal(ids[::2],ids[1::2])
        if t==0:
            np.testing.assert_array_equal(ids[::2],ids[1::2]);print('distinct', [len(np.unique(ids[i:i+6],axis=0)) for i in range(0,len(obs),6)])
        for j,i in enumerate(live):
            e=es[i];f=frame(e);c=contact(e);s=e.get_sim_state().copy();obs[i],r,_,_=e.step(a[j].tolist());ok=int(e.check_success());assert ok==int(r>0)
            hist[i].append((s,f,c,a[j],ids[j],logits[j],hid[j] if t%4==0 else None,pics[j] if t%4==0 else None,frame(e),r))
            if not ok:again.append(i)
        live=again
        if t%40==0:print('sample',group,t,len(live),round(time.monotonic()-start,1))
        if not live:break
    for l in range(0,len(obs),6):
        b=bs[l];seed=b['seed'];rows=[];chunks=[]
        for rep in range(6):
            i=l+rep;rec=hist[i];n=len(rec);y=int(rec[-1][-1]>0);ix=np.arange(0,n,4)
            d={key:np.stack(v[::4] if key in ('hidden','rgb') else v) for key,v in zip('states pre contact actions ids logits hidden rgb post reward'.split(),zip(*rec))}
            np.savez(raw/f'r{seed}_{rep}.npz',**d,u=u[i,:n],idx=ix,ok=y,sig=b['sig'])
            rows.append(dict(seed=seed,task=k,phase=b['phase'],target=b['target'],t=b['t'],rep=rep,ok=y,n=n))
            chunks.append(dict(h=d['hidden'],rgb=d['rgb'],ids=d['ids'][ix],z=d['logits'][ix],pre=d['pre'][ix],contact=d['contact'][ix],step=ix,rep=ix*0+rep,y=ix*0+y,action=d['actions'][ix],post=d['post'][ix]))
        pack={name:np.concatenate([x[name] for x in chunks]) for name in chunks[0]};rgb=pack.pop('rgb')
        pos,neg=teacher(pi,k,b['target'],rgb,pack['ids']);np.savez(raw/f't{seed}.npz',**pack,pos=pos,neg=neg,seed=seed,task=k,target=b['target'],phase=b['phase'])
        write(f'r{seed}.csv',rows);print('group',seed,[r['ok'] for r in rows],round(time.monotonic()-start,1))

if __name__=='__main__':
    for ss in seeds:
        for i,s in enumerate(ss):print('preflight',s,point(s,i>=2)['t'])
    pi=Native()
    for k,ss in enumerate(seeds):
        es=[]
        try:
            for j in [0,2]:
                group=[(s,int(j==2)) for s in ss[j:j+2] if not (root/f'r{s}.csv').exists()]
                if not group:continue
                while len(es)<6*len(group):es.append(env(k))
                roll(pi,es,k,group)
        finally:
            for e in es:e.close()
