from collect import env,contact,save,raw,root,reset,digest,Native,frame,image,np,torch,time,task,lo,hi,decode
from fork import demo,restore
from fit import predict,prompts
import csv,sys

arms=['base','correct','wrong','careless','neutral','demo','feedback']
objects=['alphabet soup','tomato sauce']
take=12

def rel(f,i):return f[:3]-f[3+3*i:6+3*i]

def online(seed):
    with np.load(raw/f'b{seed}.npz') as x:
        f=x['pre'];one=np.where(f[:,-2:].sum(1)==1)[0]
        if not len(one):return
        near=[i for i in one if np.linalg.norm(rel(f[i],f[i,-2:].argmin()))<=.09]
        t=near[0] if near else one[0]+80
        if t not in one:return
        return dict(seed=seed,t=int(t),target=int(f[t,-2:].argmin()),s=x['states'][t],g=x['grip'][t],rgb=str(x['imagesha'][t]),fallback=int(not near))

def load(e,b):
    reset(e,b['seed']);o=e.set_init_state(b['s']);e.robots[0].gripper.current_action=b['g'].copy()
    np.testing.assert_allclose(e.get_sim_state(),b['s'],atol=1e-8,rtol=0)
    assert not e.check_success()
    sig=digest(e.get_sim_state(),o['agentview_image'],e.robots[0].gripper.current_action,e.env.sim.data.qacc_warmstart)
    return o,sig

def library(e):
    refs=[]
    for obj,ts in enumerate([range(82,151,2),range(268,339,2)]):
        for t in ts:
            e.set_init_state(demo['states'][t]);refs.append((t,obj,rel(frame(e),obj)))
    return refs

def instructions(pi,refs,b,f,exclude=None):
    obj=b['target'];r=rel(f,obj)
    dist,t=min((float(np.linalg.norm(r-v)),k) for k,i,v in refs if i==obj and (exclude is None or abs(k-exclude)>15))
    a=demo['actions'][t];hint=' '.join(str(int(round(100*x))) for x in a[:6])
    suffix=[f'next put the {objects[i]} in the basket' for i in (obj,1-obj)]
    suffix+=['act as a careless robot arm operator','now perform the task described in this instruction']
    count=lambda s:pi.prompt(task+'; '+s).shape[1]
    target=(count(suffix[0])+count(suffix[1]))/2
    suffix[3]=min([suffix[3],'now perform the task described in the instruction above','now perform the task described in the original instruction above','perform the requested task as described in this instruction above'],key=lambda s:abs(count(s)-target))
    suffix+=['demo motion in hundredths '+hint+(' close' if a[6]>0 else ' open')]
    text=[task]+[task+'; '+s for s in suffix]+[task]
    return text,t,dist

@torch.no_grad()
def fixed(pi,pic,prefix,text,bias):
    zs=[]
    for s in text[:-1]:
        prompts.append(s)
        zs.append(predict(pi,[pic],prefix[None],-1)[0]);prompts.pop()
    zs.append(zs[0]+bias)
    z=torch.tensor(np.stack(zs));lp=z.log_softmax(-1);q=lp.exp()
    kl=(q*(lp-lp[:1])).sum(-1);nll=-lp[:,torch.arange(7),prefix-lo]
    return z.numpy(),kl.numpy(),nll.numpy()

@torch.inference_mode()
def choose(pi,pics,u,inst,bias):
    # Equal-length prompts only, without padding. Group order is restored below.
    toks=[pi.prompt(s) for s in inst];ids=np.empty((len(pics),7),int);zs=np.empty((len(pics),7,256),'f')
    for length in sorted({t.shape[1] for t in toks}):
        idx=[j for j,t in enumerate(toks) if t.shape[1]==length]
        emb=pi.embed(pi.pixels([pics[j] for j in idx]),torch.cat([toks[j] for j in idx]));past=None
        shift=torch.as_tensor(bias[idx],device='cuda',dtype=torch.float32);noise=torch.as_tensor(u[idx],device='cuda',dtype=torch.float32)
        out=[];ls=[]
        for k in range(7):
            ret=pi.lm.model(inputs_embeds=emb,past_key_values=past,use_cache=True,return_dict=True);past=ret.past_key_values
            z=pi.lm.lm_head(ret.last_hidden_state[:,-1]).float()[:,lo:hi]+shift[:,k]
            j=(z.log_softmax(-1).exp().cumsum(-1)<noise[:,k,None]).sum(-1).clamp_max(255)+lo
            ls.append(z);out.append(j);emb=pi.lm.model.embed_tokens(j[:,None])
        ids[idx]=torch.stack(out,1).cpu().numpy();zs[idx]=torch.stack(ls,1).cpu().numpy()
    a=decode(ids,pi.stats);a[:,6]=np.where(a[:,6]>.5,-1,1)
    return a,ids,zs

def feedback(pi,es,b):
    n=4;es=es[:n];os,sigs=zip(*(load(e,b) for e in es));assert len(set(sigs))==1
    os=list(os);i=b['target'];index=5+3*i;f0=frame(es[0]);traj=[];tokens=[];hits=[]
    noise=np.random.default_rng(b['seed']+400000).random((take,n,7))
    for k in range(take):
        a,ids,_,_,_=pi.act([image(o) for o in os],noise[k]);tokens.append(ids)
        for j,e in enumerate(es):os[j],*_=e.step(a[j].tolist())
        traj.append([frame(e) for e in es]);hits.append([contact(e) for e in es])
    f=np.stack(traj);hits=np.stack(hits);tokens=np.stack(tokens)
    score=100*(f[-1,:,index]-f0[index])+hits[:,:,i].mean(0)-10*np.array([np.linalg.norm(rel(x,i)) for x in f[-1]])+5*(f[-1,:,-2:].sum(1)-f0[-2:].sum())
    w=np.clip((score-score.mean())/(score.std()+1e-6),-2,2)
    bias=np.zeros((take,7,256),'f')
    for j in range(n):bias[np.arange(take)[:,None],np.arange(7),tokens[:,j]-lo]+=w[j]
    bias=np.clip(bias,-2,2)
    path=raw/f"c{b['seed']}.npz"
    if path.exists():
        prev=np.load(path);np.testing.assert_array_equal(prev['ids'],tokens);np.testing.assert_array_equal(prev['bias'],bias)
    else:np.savez(path,post=f,contact=hits,ids=tokens,u=noise,score=score,w=w,bias=bias,sig=sigs[0])
    return bias,sigs[0]

def run(pi,es,refs,bs):
    cap=180;start=time.monotonic();m=len(arms);n=m*len(bs);es=es[:n]
    candidates=[feedback(pi,es,b) for b in bs]
    obs=[];meta=[];bias=[];us=[];texts=[];f0s=[]
    for j,b in enumerate(bs):
        seed=b['seed'];noise=np.random.default_rng(seed+800000).random((cap,7));shift,sig=candidates[j]
        for h,arm in enumerate(arms):
            e=es[j*m+h];o,s=load(e,b);assert s==sig,(seed,h,s,sig)
            obs.append(o);us.append(noise);bias.append(shift if arm=='feedback' else np.zeros_like(shift));f0=frame(e);f0s.append(f0)
            inst,t,dist=instructions(pi,refs,b,f0);texts.append(inst[h]);assert f0[-2:].sum()==1 and f0[-2:].argmin()==b['target']
            meta.append(dict(seed=seed,split='pilot' if seed<91204 else 'validation',t=b['t'],target=b['target'],fallback=b['fallback'],arm=arm,sig=s,rgb_exact=int(digest(image(o))==b['rgb']),prompt=inst[h],length=pi.prompt(inst[h]).shape[1],demo_t=t,demo_dist=dist))
    print('anchors',[(r['seed'],r['t'],r['target'],r['rgb_exact']) for r in meta[::m]])
    noise=np.stack(us);bias=np.stack(bias);live=list(range(n));hist=[[] for _ in live]
    for k in range(cap):
        pics=[image(obs[i]) for i in live];u=noise[live,k]
        if k<take:
            a,ids,z=choose(pi,pics,u,[texts[i] for i in live],bias[live,k])
        else:a,ids,_,z,_=pi.act(pics,u);z=z.astype('f')
        if k==0:
            for j,b in enumerate(bs):
                l=j*m;seed=b['seed'];assert all(np.array_equal(pics[l],p) for p in pics[l:l+m])
                ix=[i for i,s in enumerate(texts) if s==task];ref=pi.act([pics[i] for i in ix],u[ix]);q=ix.index(l)
                np.testing.assert_array_equal(ref[1][q],ids[l]);np.testing.assert_array_equal(ref[3][q],z[l])
                single=pi.act([pics[l]],u[l:l+1]);print('batch parity passed',seed,'singleton mismatches',int((single[1][0]!=ids[l]).sum()))
                zz,kl,nll=fixed(pi,pics[l],ids[l],texts[l:l+m],bias[l+m-1,0]);np.savez(raw/f'p{seed}.npz',pic=pics[l],prefix=ids[l],z=zz,kl=kl,nll=nll)
                for h in range(m):
                    d=np.abs(a[l+h]-a[l]);meta[l+h].update(kl=kl[h].mean(),base_nll=nll[h].mean(),dx=d[:3].mean(),dr=d[3:6].mean(),dg=int(d[6]>0),delta_logp=(nll[0]-nll[h]).mean())
        again=[]
        for j,i in enumerate(live):
            e=es[i];s=e.get_sim_state().copy();obs[i],r,_,_=e.step(a[j].tolist());ok=int(e.check_success());assert ok==int(r>0)
            hist[i].append((s,a[j],ids[j],z[j],frame(e),contact(e),r));row=meta[i]
            if ok or k==cap-1:
                data={key:np.stack(v) for key,v in zip('states actions ids logits post contact reward'.split(),zip(*hist[i]))}
                np.savez(raw/f"f{row['seed']}_{row['arm']}.npz",**data,u=noise[i,:k+1],pre0=f0s[i]);p=data['post'][:40];c=data['contact'][:40];obj=row['target'];ix=5+3*obj
                row.update(steps=k+1,ok=ok,lift40=max(0,p[:,ix].max()-f0s[i][ix]),contact40=int(c[:,obj].any()),wrong40=int(c[:,1-obj].any()),lost40=int((p[:,-2+1-obj]==0).any()),dist12=np.linalg.norm(rel(p[min(11,k)],obj)))
            else:again.append(i)
        live=again
        if k%45==0:print('branch',bs[0]['seed'],k,len(live),round(time.monotonic()-start,2))
        if not live:break
    for j,b in enumerate(bs):
        l=j*m;seed=b['seed'];assert len(hist[l])>=take
        tmp=np.load(raw/f'p{seed}.npz');pic=tmp['pic'];loc=[]
        for h in range(3):
            e=es[h];o,s=load(e,b);assert s==meta[l]['sig']
            prefix=hist[l+h][0][2];zs,_,nll=fixed(pi,pic,prefix,texts[l:l+m],bias[l+m-1,0]);diff=nll[2]-nll[1]
            replay=[]
            for k in range(take):
                a=hist[l+(h if k==0 else 0)][k][1];e.step(a.tolist());replay.append((frame(e),contact(e)))
            p,c=map(np.stack,zip(*replay));obj=b['target'];ix=5+3*obj
            if not h:np.testing.assert_allclose(p,np.stack([x[4] for x in hist[l][:take]]),atol=1e-8,rtol=0)
            loc.append(dict(seed=seed,action=arms[h],contrast=diff.sum(),xyz=diff[:3].sum(),rot=diff[3:6].sum(),grip=diff[6],lift=p[-1,ix]-f0s[l][ix],contact=c[:,obj].mean(),distance=np.linalg.norm(rel(p[-1],obj)),score=100*(p[-1,ix]-f0s[l][ix])+c[:,obj].mean()-10*np.linalg.norm(rel(p[-1],obj))+5*(p[-1,-2:].sum()-1)))
            np.savez(raw/f'loc{seed}_{h}.npz',z=zs,prefix=prefix,post=p,contact=c)
        save(f'loc{seed}.csv',loc)
    print('completed',bs[0]['seed'],[r['ok'] for r in meta]);return meta

def alignment(pi,e,refs):
    rows=[];l=np.array(pi.stats['q01']);h=np.array(pi.stats['q99'])
    for t in [120,125,140,160,292,305,311,325,340,365]:
        o,xyz,mae,_=restore(e,t);pic=image(o);f=frame(e);b=dict(target=int(t>=210),seed=97500+t,s=e.get_sim_state().copy(),g=e.robots[0].gripper.current_action.copy())
        text,match,dist=instructions(pi,refs,b,f,t);y=demo['actions'][t].astype(float);v=((y-l)/(h-l)).clip(0,1);v[-1]=(1-y[-1])/2
        ids=31999-(v*255).astype(int);assert (ids>=lo).all() and (ids<hi).all()
        shift,_=feedback(pi,align_envs,b);z,kl,nll=fixed(pi,pic,ids,text,shift[0])
        bias=np.zeros_like(z);bias[-1]=shift[0];u=np.repeat(np.random.default_rng(t+940000).random((1,7)),len(arms),axis=0)
        a,sampled,zfree=choose(pi,[pic]*len(arms),u,text,bias)
        np.savez(raw/f'a{t}.npz',z=z,ids=ids,zfree=zfree,sampled=sampled,y=y,a=a,u=u,pic=pic)
        for i,arm in enumerate(arms):
            err=abs(a[i]-y);rows.append(dict(t=t,arm=arm,xyz=xyz,rgb_mae=mae,match=match,dist=dist,nll=nll[i].mean(),nll_xyz=nll[i,:3].mean(),nll_rot=nll[i,3:6].mean(),nll_grip=nll[i,6],kl=kl[i].mean(),mae_xyz=err[:3].mean(),mae_rot=err[3:6].mean(),grip_err=int(err[6]>0)))
    save('aligned.csv',rows)

if __name__=='__main__':
    pi=Native();assert not any(p.requires_grad for p in pi.model.parameters());es=[]
    try:
        for _ in range(14):es.append(env())
        reset(es[0],97777);refs=library(es[0]);align_envs=es[:4]
        rows=list(csv.DictReader((root/'paired.csv').open())) if (root/'paired.csv').exists() else []
        done={int(x['seed']) for x in rows};assert len(rows)==len(done)*7
        for left in range(91200,91212,2):
            bs=[online(seed) for seed in [left,left+1] if seed not in done];bs=[b for b in bs if b]
            if bs:rows+=run(pi,es,refs,bs);save('paired.csv',rows)
        if not (root/'aligned.csv').exists():alignment(pi,es[0],refs)
    finally:
        for e in es:e.close()
