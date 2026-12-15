"""One-demonstration initialization and two on-policy rounds. No held-out inputs."""
from oneshot_plan import *
from original_fit import masks,teacher,terms
import torch, time, math

def delta_hash(t):
    return hashlib.sha256(t.detach().float().cpu().contiguous().numpy().tobytes()).hexdigest()

def load_state(label):
    p=checkpoint(label)
    info,=read(p.parent/'checkpoint.csv')
    assert info['label']==label and sha(p)==info['sha256']
    st=torch.load(p,map_location='cpu',weights_only=True)
    assert st['label']==label and st['parent']==info['parent']
    for k in ('delta','ema'):
        assert st[k].shape==(256,4096) and torch.isfinite(st[k]).all() and delta_hash(st[k])==info[k]
    return st

def commit(label,st,trace,extra=None):
    out=root/label
    tmp=root/(label+'.partial')
    assert not out.exists()
    tmp.mkdir()
    st['label']=label
    torch.save(st,tmp/'weights.pt')
    fixed(tmp/'trace.csv',trace)
    if extra:
        for name,rows in extra.items():
            if rows:fixed(tmp/name,rows)
    fixed(tmp/'checkpoint.csv',[dict(label=label,parent=st['parent'],step=st['step'],sha256=sha(tmp/'weights.pt'),
          delta=delta_hash(st['delta']),ema=delta_hash(st['ema']),trace=sha(tmp/'trace.csv'))])
    tmp.rename(out)
    load_state(label)
    print('saved',label,sha(checkpoint(label)),flush=True)

def demo_images():
    from PIL import Image
    assert sha(demo)==demo_hash
    with np.load(demo,allow_pickle=False) as z:
        images=z['agentview_rgb'][:-1]
    assert len(images)==387
    return np.stack([np.asarray(Image.fromarray(im[::-1,::-1]).resize((224,224),Image.Resampling.LANCZOS)) for im in images])

@torch.no_grad()
def sample_features(pi,images,w=None):
    u=np.random.default_rng(95783).random((len(images),7))
    chunks=[]
    for i in range(0,len(images),10):
        batch=images[i:i+10]
        dw=None if w is None else w[None].expand(len(batch),-1,-1).contiguous()
        _,ids,stats,old,h,z=pi.act(batch,u[i:i+10],delta=dw)
        chunks.append((h,z,ids,stats,old))
    h,z,ids,stats,old=map(np.concatenate,zip(*chunks))
    fp32(old,ids,u,stats)
    return h,z,ids,float(stats[:,:,1].mean())

@torch.no_grad()
def features(pi,images,ids,prompt):
    hs=[];zs=[];p=pi.prompt(prompt)
    for i in range(0,len(images),10):
        pix=pi.pixels(images[i:i+10])
        em=pi.embed(pix,p)
        prefix=pi.lm.model.embed_tokens(torch.as_tensor(ids[i:i+10,:6].copy(),device='cuda',dtype=torch.long))
        h=pi.lm.model(inputs_embeds=torch.cat([em,prefix],1),use_cache=False,return_dict=True).last_hidden_state[:,-7:]
        zs.append(pi.lm.lm_head(h)[:,:,31744:32000].float().cpu().numpy())
        hs.append(h.half().cpu().numpy())
    return np.concatenate(hs),np.concatenate(zs)

def warm(pi):
    assert os.environ['CUDA_VISIBLE_DEVICES']==uuid
    pi.ids=pi.prompt(task)
    zero=torch.zeros(256,4096)
    if not (root/'A').exists():
        commit('A',dict(delta=zero,ema=zero.clone(),step=0,parent=sha(root/'model.csv')), [dict(label='A',norm=0)])
    assert not load_state('A')['delta'].count_nonzero()
    if all((root/a).exists() for a in 'BS'):
        for a in 'BS':load_state(a)
        return
    images=demo_images()
    sample,z0,own,rawH=sample_features(pi,images)
    base=torch.as_tensor(z0,device='cuda').float()
    own_h=torch.as_tensor(sample,device='cuda').float()
    old=base.log_softmax(-1)
    for a in 'BS':
        if (root/a).exists():
            load_state(a);continue
        t=time.monotonic()
        if a=='B':
            h=own_h;z=base;ids=own;labels=None
        else:
            with np.load(demo,allow_pickle=False) as data:ids=quant(data['actions'][1:])
            assert hashlib.sha256(ids.astype('<i8').tobytes()).hexdigest()==read(root/'demo.csv')[0]['sft_labels']
            h,z=features(pi,images,ids,task)
            h=torch.as_tensor(h,device='cuda').float();z=torch.as_tensor(z,device='cuda').float()
            labels=torch.as_tensor(ids-31744,device='cuda').long()
        w=torch.zeros_like(zero,device='cuda',requires_grad=True)
        opt=torch.optim.Adam([w],lr=2e-5)
        trace=[]
        for i in range(11):
            p=(z+h@w.T).log_softmax(-1)
            loss=-(p.exp()*p).sum(-1).mean() if a=='B' else -p.gather(-1,labels[...,None]).mean()
            with torch.no_grad():
                probe=(base+own_h@w.T).log_softmax(-1)
                H=float(-(probe.exp()*probe).sum(-1).mean())
                kl=float((old.exp()*(old-probe)).sum(-1).mean())
                trace.append(dict(label=a,step=i,loss=float(loss),H=H,kl=kl,norm=float(w.norm()),frames=387))
            if i<10:
                opt.zero_grad(set_to_none=True);loss.backward()
                assert torch.isfinite(w.grad).all()
                opt.step()
        assert float(w.detach().norm())>0 and abs(trace[0]['H']-rawH)<1e-5
        _,_,newids,newH=sample_features(pi,images,w.detach())
        info=dict(label=a,demo=demo_hash,expert=int(a=='S'),prefix='policy' if a=='B' else 'expert',
            labels_hash=hashlib.sha256(ids.astype('<i8').tobytes()).hexdigest(),initial_H=rawH,resampled_H=newH,
            changed=float((own!=newids).mean()),seconds=time.monotonic()-t)
        v=w.detach().cpu()
        commit(a,dict(delta=v,ema=v.clone(),step=0,parent=sha(checkpoint('A'))),trace,{'init.csv':[info]})

def routing(rows):
    assert len(rows)==32
    out=[]
    for i in range(0,32,8):
        s=rows[i:i+8];assert len({r['initial'] for r in s})==len({r['seed'] for r in s})==1
        y=[int(r['ok']) for r in s];hist={}
        for j,r in enumerate(s):
            assert int(r['rep'])==j and sha(Path(r['file']))==r['sha256']
            if y[j]:
                with np.load(r['file'],allow_pickle=False) as u:hist[j]=history(2,u['post'])
        for j,(adv,sib,d) in enumerate(group(y)):
            r=s[j];first,tie=hist.get(sib,(-1,0))
            out.append(dict(seed=r['seed'],rep=j,n=int(r['n']),ok=y[j],wins=sum(y),adv=adv,available=int(sib>=0),
                sibling=sib,first=first,tie=tie,sdpo=d,grpo=1-d,fallback=int(not y[j] and sib<0),
                student=r['sha256'],teacher=s[sib]['sha256'] if d else ''))
    return out

def dataset(pi,rows,routes,algo):
    total=sum(q['n'] for q in routes)*7
    def buf(*dims,dtype=torch.float32):return torch.zeros((total,*dims),device='cuda',dtype=dtype)
    x=dict(h=buf(4096,dtype=torch.float16),z=buf(256),behavior=buf(256),th=buf(4096,dtype=torch.float16),
           tz=buf(256),adv=buf(),y=buf(dtype=torch.bool),avail=buf(dtype=torch.bool),ids=buf(dtype=torch.long))
    info=[];off=0
    for r,q in zip(rows,routes):
        n=q['n'];sl=slice(off,off+n*7);off+=n*7
        x['adv'][sl]=q['adv'];x['y'][sl]=bool(q['ok']);x['avail'][sl]=bool(q['available'])
        with np.load(r['file'],allow_pickle=False) as z:
            for k,f in [('h','hidden'),('z','logits'),('behavior','old')]:
                x[k][sl]=torch.from_numpy(z[f].reshape(-1,x[k].shape[1]))
            ids=z['ids'];x['ids'][sl]=torch.from_numpy(ids.reshape(-1)-31744)
            if algo=='srpo' and q['sdpo']:
                t=time.monotonic();images=z['rgb'];m=mode(2,q['first'],z['pre'])
                assert np.array_equal(z['imagesha'],[hashlib.sha256(a.tobytes()).hexdigest() for a in images])
                hh=np.empty((n,7,4096),np.float16);zz=np.empty((n,7,256),np.float32)
                for sub in (0,1):
                    idx=np.flatnonzero(m==sub)
                    if len(idx):hh[idx],zz[idx]=features(pi,images[idx],ids[idx],task+'; next '+parts[sub])
                x['th'][sl]=torch.from_numpy(hh.reshape(-1,4096));x['tz'][sl]=torch.from_numpy(zz.reshape(-1,256))
                info.append(dict(seed=q['seed'],rep=q['rep'],sibling=q['sibling'],student=q['student'],teacher=q['teacher'],
                   frames=n,soup=int((m==0).sum()),sauce=int((m==1).sum()),prefix=hashlib.sha256(ids[:,:6].tobytes()).hexdigest(),
                   seconds=time.monotonic()-t))
    assert off==total
    return x,info

def online(pi,a,r):
    label=a+str(r);pool=root/poolname(a,r);prev=source(a,r)
    if (root/label).exists():
        assert load_state(label)['parent']==sha(checkpoint(prev));return
    rows=read(pool/'episodes.csv')
    assert rows==read(pool/'checked.csv') and all(t['policy']==sha(checkpoint(prev)) for t in rows)
    algo='grpo' if a in 'CE' else 'srpo'
    routes=routing(rows);t=time.monotonic();x,info=dataset(pi,rows,routes,algo)
    st=load_state(prev);start=st['delta'].cuda();w=start.clone().requires_grad_();ema=st['ema'].cuda().clone()
    opt=torch.optim.AdamW([w],lr=5e-6,weight_decay=.01)
    if 'optimizer' in st:opt.load_state_dict(st['optimizer'])
    else:assert r==1 and torch.equal(start,ema)
    s,g,d=masks(x,algo);n=len(s);assert int(g.sum()+d.sum())==n and not s.any()
    assert int(d.sum())==7*sum(b['frames'] for b in info)
    effective=int(((g & x['adv'].ne(0))|d).sum())
    old=x['behavior'].log_softmax(-1)
    rec=x['z']+x['h'].float()@start.T
    err=float((rec-x['behavior']).abs().max());assert err<1e-4,err
    trace=[];updated=st['step']
    for i in range(1,11):
        lr=5e-6*min(1.,((r-1)*10+i)/10);opt.param_groups[0]['lr']=lr;opt.zero_grad(set_to_none=True)
        q,h,wt=teacher(x,ema,d,True)
        if len(wt):assert abs(float(wt.mean())-1)<2e-6
        loss=torch.zeros(3,device='cuda');off=0;norm=0.
        if effective:
            for k in range(0,n,4096):
                sl=slice(k,min(k+4096,n));num=int(d[sl].sum());sub=slice(off,off+num)
                p=(x['z'][sl]+x['h'][sl].float()@w.T).log_softmax(-1)
                v=torch.stack(terms(p,old[sl],x['ids'][sl],x['adv'][sl],q[sub],wt[sub],s[sl],g[sl],d[sl]))/n
                v.sum().backward();loss+=v.detach();off+=num
            assert off==len(wt)
            norm=float(torch.nn.utils.clip_grad_norm_([w],1.,error_if_nonfinite=True))
            opt.step();updated+=1
            if algo=='srpo':
                with torch.no_grad():ema.mul_(.95).add_(w,alpha=.05)
        with torch.no_grad():
            p=(x['z']+x['h'].float()@w.T).log_softmax(-1)
            kl=float((old.exp()*(old-p)).sum(-1).mean());H=float(-(p.exp()*p).sum(-1).mean())
            assert math.isfinite(kl) and kl>=-1e-6
            trace.append(dict(label=label,step=i,actual=updated,lr=lr,grpo=int(g.sum()),sdpo=int(d.sum()),effective=effective,
                tokens=n,pg=float(loss[1]),js=float(loss[2]),H=H,kl=kl,teacher_H=float(h.mean()) if len(h) else '',
                weight=float(wt.mean()) if len(wt) else '',ess=float(wt.sum()**2/wt.square().sum()) if len(wt) else '',
                norm=norm,update=float((w-start).norm()),total_norm=float(w.norm()),ema_norm=float(ema.norm()),reconstruction=err))
    if updated:assert int(next(iter(opt.state.values()))['step'])==updated
    lineage=dict(source=prev,parent=sha(checkpoint(prev)),pool=pool.name,data=sha(pool/'episodes.csv'),
                 start=delta_hash(start),ema_start=delta_hash(st['ema']),algo=algo,teacher_frames=sum(b['frames'] for b in info),
                 teacher_seconds=sum(b['seconds'] for b in info),seconds=time.monotonic()-t)
    commit(label,dict(delta=w.detach().cpu(),ema=ema.cpu(),optimizer=opt.state_dict(),step=updated,parent=lineage['parent']),
           trace,{'routes.csv':routes,'teachers.csv':info,'lineage.csv':[lineage]})
