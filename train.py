from pathlib import Path
import numpy as np, torch, json, time
import torch.nn.functional as F
def dump(path,d):Path(path).write_text(json.dumps(d,allow_nan=False))
def read(path):return json.loads(Path(path).read_text())
def init(e,propose,features,task):
    d=dict(np.load('demo0.npz'))
    e.reset(81101)
    assert e.task_text==[task] and d['rewards'][-1]==1
    samples=[]; raw={}
    for t in range(0,len(d['actions'])-49,10):
        b={'task':[task],'observation.state':torch.tensor(np.r_[d['ee_states'][t],d['gripper_states'][t]]).float()[None]}
        for cam,k in [('agentview_rgb','image'),('eye_in_hand_rgb','image2')]:
            im=torch.tensor(d[cam][t]).permute(2,0,1)[None].flip((2,3)).float()/255.
            b['observation.images.'+k]=F.interpolate(im,size=(256,256),mode='bilinear',align_corners=False)
        a=propose(b,10100+t); raw[str(t)]=a
        err=((a-d['actions'][None,t:t+50])**2).mean((1,2))
        samples.append(dict(t=t,x=features(a).tolist(),err=err.tolist(),y=int(err.argmin())))
    np.savez('raw/demo_candidates.npz',**raw);dump('demo_features.json',samples)
    x=torch.tensor([s['x'] for s in samples]);y=torch.tensor([s['y'] for s in samples]);w=torch.zeros(49,requires_grad=True)
    opt=torch.optim.Adam([w],lr=.015);hist=[]
    for j in range(10):
        loss=F.cross_entropy(x@w,y);opt.zero_grad();loss.backward();opt.step()
        hist.append(float(loss.detach()))
    dump('ck/E0.json',dict(w=w.tolist(),history=hist));print('SFT',hist,flush=True)

def entropy(lp):return -(lp.exp()*lp).sum(-1)
def bank(rows):
    refs=[]
    for r in rows:
        if not r['ok']:continue
        with np.load('raw/'+r['name']+'.npz') as f:
            for j,c in enumerate(r['ch']):
                refs.append((r['name'],r['frames'][j*50],f[f'{j}_a'][c['i']]))
    return refs
def context(f):return np.r_[f['ee'],np.ravel(f['pos']),np.array(f['grip'])*2,np.array(f['pred'])*.5]
def teach(refs,name,f,a,lp):
    # Frozen student plus a non-parametric privileged-context logit correction.
    candidates=[r for r in refs if r[0]!=name]
    if not candidates:return lp,None
    d=np.linalg.norm(np.stack([context(r[1]) for r in candidates])-context(f),axis=1)
    k=d.argmin();who,_,ref=candidates[k]
    err=torch.tensor(((a-ref)**2).mean((1,2)))
    score=-.7*(err-err.mean())/(err.std(unbiased=False)+.01)
    return (lp+score).log_softmax(-1),[who,float(d[k])]
def getrows(src):return [read(f'data/{src}_{s}_{r}.json') for s in range(81200,81208) for r in range(8)]
def em(w,rows):
    for arm,records in [('EM1',[c for r in rows[:8] for c in r['ch']]),('EM2',read('demo_features.json'))]:
        x=torch.tensor([c['x'] for c in records]);v=w.clone().requires_grad_();opt=torch.optim.Adam([v],lr=.02);hist=[]
        for j in range(11):
            loss=entropy((x@v).log_softmax(-1)).mean();hist.append(loss.item())
            if j in [1,5,10]:dump('ck/'+arm+('' if j==10 else '_'+str(j))+'.json',dict(w=v.tolist(),h=hist))
            if j<10:opt.zero_grad();loss.backward();opt.step()
        print(arm,hist)
def fit(src='E0'):
    start=time.monotonic();rows=getrows(src);w=torch.tensor(read('ck/'+src+'.json')['w'])
    if src=='E0':em(w,rows)
    for n in [32,64]:
        sample=rows[:n];t=time.monotonic();refs=bank(sample);items=[];groups=[]
        for k in range(0,n,8):
            group=sample[k:k+8];assert len({r['initial'] for r in group})==1
            R=np.array([r['ok'] for r in group]);groups.append(int(R.sum()));A=(R-R.mean())/(R.std()+1e-6)
            for r,adv in zip(group,A):
                with np.load('raw/'+r['name']+'.npz') as f:
                    for j,c in enumerate(r['ch']):
                        x=torch.tensor(c['x']);old=(x@w).log_softmax(-1);torch.testing.assert_close(old.exp(),torch.tensor(c['p']))
                        q,match=teach(refs,r['name'],r['frames'][50*j],f[f'{j}_a'],old)
                        items.append(dict(name=r['name'],j=j,x=c['x'],i=c['i'],q=q.tolist(),match=match,adv=float(adv),ok=r['ok']))
        cost=time.monotonic()-t
        dump(f'teacher_{src}_{n}.json',dict(groups=groups,seconds=cost,items=items))
        print(src,n,groups,'teacher sec',cost)
        x,i,q,adv,ok=[torch.tensor([v[key] for v in items]) for key in ('x','i','q','adv','ok')];ok=ok.bool();allmask=ok|~ok
        old=(x@w).log_softmax(-1);idx=torch.arange(len(i));ol=old[idx,i]
        masks={'E1':(allmask,None),'E2':(~ok,ok),'E3':(ok,~ok),'E4':(None,allmask),'E5':(allmask,allmask),'Sonly':(None,ok),'Fonly':(~ok,None),'E6':(~ok,ok)}
        for arm in (['E1','E2','E3','E4','E5','Sonly','Fonly'] if src=='E0' else ['E6']):
            mg,md=masks[arm];v=w.clone().requires_grad_();opt=torch.optim.Adam([v],lr=.015);hist=[];t=time.monotonic()
            for step in range(11):
                lp=(x@v).log_softmax(-1);ratio=(lp[idx,i]-ol).exp();kl=(lp.exp()*(lp-q)).sum(-1)
                pg=-torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv)
                def avg(a,m):return a[m].mean() if m is not None and m.any() else v.sum()*0
                g=avg(pg,mg);d=avg(kl,md)
                def grad(z):return torch.autograd.grad(z,v,retain_graph=True)[0]
                gg,gd=grad(g),grad(d)
                rec=dict(step=step,grpo=g.item(),sdpo=d.item(),norm_g=gg.norm().item(),norm_d=gd.norm().item(),dot=(gg@gd).item(),kl=(lp.exp()*(lp-old)).sum(-1).mean().item(),clip=float(((ratio-1).abs()>.2).float().mean()))
                for label,m in [('pos',ok),('neg',~ok)]:
                    rec[label]=dict(h=avg(entropy(lp),m).item(),dlp=avg(lp[idx,i]-ol,m).item(),to_teacher=avg(kl,m).item(),p=avg(lp[idx,i].exp(),m).item())
                hist.append(rec)
                if step in (1,5,10):
                    label=arm+('_32' if n==32 else '')+('_step'+str(step) if step<10 else '')
                    dump('ck/'+label+'.json',dict(w=v.tolist(),history=hist,ng=int(mg.sum()) if mg is not None else 0,nd=int(md.sum()) if md is not None else 0,seconds=time.monotonic()-t))
                if step<10:
                    opt.zero_grad();(g+d).backward();opt.step()
        print('elapsed',time.monotonic()-start)
