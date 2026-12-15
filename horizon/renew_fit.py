"""Matched acquisition arms: fixed optimizer, slots and calibration layout budget."""
from renew_data import *
from transport_fit import Adapter,logits,loss,Native,lo,hi
import torch,time,math
def install(pi,arm):
    if arm=='base':return None
    if arm=='old':
        from retry_fit import install as original
        return original(pi,'fresh')
    r,=[x for x in read(root/'fits.csv') if x['arm']==arm]
    p=root/(arm+'.pt');assert sha(p)==r['sha256']
    ad=Adapter(pi);ad.copy(torch.load(p,map_location='cpu',weights_only=True))
    ad.scale(float(r['scale']));return ad
@torch.no_grad()
def cache(pi):
    d=selected();fixed(root/'selection.csv',d);pool={}
    for side in train+['cal']:
      for k in ks:
        items=[samples(r) for r in d if int(r['task'])==k and r['side']==side]
        rgb,y=[np.concatenate(v,axis=0) for v in zip(*items)]
        assert len(y)==(12 if side=='cal' else 48)
        perm=list(range(len(y)));random.Random(seed+k+30).shuffle(perm)
        rgb=rgb[perm];y=y[perm];p=pi.prompt(tasks[k][1])
        ys=torch.tensor(y,device='cuda',dtype=torch.long);pix=pi.pixels(rgb)
        for i in range(0,len(y),4):
            lab=ys[i:i+4]
            emb=torch.cat((pi.embed(pix[i:i+4],p),pi.lm.model.embed_tokens(lab[:,:6])),1)
            ret=pi.lm.model(inputs_embeds=emb,use_cache=False,output_hidden_states=True,return_dict=True)
            h=ret.hidden_states[28].clone();z=pi.lm.lm_head(ret.last_hidden_state[:,-7:])[:,:,lo:hi].float().contiguous()
            replay=logits(pi,h);assert torch.equal(z,replay),float((z-replay).abs().max())
            val=(h,lab-lo,z);del ret
            pool.setdefault(side,[]).append((k,*val))
    assert len(pool['cal'])==12
    assert all(len(pool[a])==48 and [m[0] for m in pool[a]]==[m[0] for m in pool['fresh']] for a in train)
    return pool
@torch.no_grad()
def metric(pi,batches):
    kl=[];nll=[]
    for k,h,y,z in batches:
        old=z.double().log_softmax(-1);new=logits(pi,h)
        kl.append((old.exp()*(old-new.double().log_softmax(-1))).sum(-1).mean())
        nll.append(loss(new,y))
    a=float(torch.stack(kl).mean());b=float(torch.stack(nll).mean())
    assert a>=-1e-13 and math.isfinite(a) and math.isfinite(b)
    return a,b
def learn(pi,pool,arm):
    ad=Adapter(pi);orig=ad.values()
    assert metric(pi,pool['cal'])[0]==0
    opt=torch.optim.AdamW(ad.par,lr=.0005,weight_decay=0.)
    order=list(range(48));random.Random(seed+1).shuffle(order);trace=[]
    for t,i in enumerate(order,1):
        k,h,y,z=pool[arm][i]
        opt.zero_grad(set_to_none=True)
        val=loss(logits(pi,h),y);assert torch.isfinite(val)
        val.backward()
        grad=torch.nn.utils.clip_grad_norm_(ad.par,1.,error_if_nonfinite=True)
        assert float(grad)>0 and all(p.grad is not None for p in ad.par)
        assert all(p.grad is None for p in pi.model.parameters() if not p.requires_grad)
        trace.append(dict(arm=arm,step=t,task=k,task_index=i//12,slot=i%12,nll=float(val.detach()),norm=float(grad)))
        opt.step()
        if t%12==0:print('trained',arm,t,flush=True)
    vals=ad.values();assert all(not torch.equal(a,b) for a,b in zip(vals,orig))
    raw=metric(pi,pool['cal'])[0];ad.remove()
    assert metric(pi,pool['cal'])[0]==0
    return dict(raw=raw,vals=vals,trace=trace,change=sum(float((a-b).square().sum()) for a,b in zip(vals,orig))**.5)
def fit():
    assert os.environ['CUDA_VISIBLE_DEVICES']==uuid
    begin=time.monotonic();pi=Native();pool=cache(pi)
    print('verified 240 cached frames',flush=True)
    prior,=read(root/'parent.csv')
    ad=install(pi,'old')
    old_kl=metric(pi,pool['cal'])[0]
    assert abs(old_kl-float(prior['cal_kl']))<1.e-8,(old_kl,prior['cal_kl'])
    ad.remove();print('verified old calibration',old_kl)
    before={a:metric(pi,pool[a])[1] for a in train}
    data={a:learn(pi,pool,a) for a in train}
    fixed(root/'updates.csv',[r for a in train for r in data[a]['trace']])
    target=min(old_kl,*(data[a]['raw'] for a in train))
    assert target>=1e-5
    rows=[];grid=[];cross=[]
    for arm in train:
        r=data[arm];ad=Adapter(pi);ad.copy(r['vals'])
        lower=0.;upper=1.;best=(abs(target-r['raw']),1.,r['raw'])
        if r['raw']>target:
            for i in range(14):
                x=(lower+upper)/2;ad.scale(x);val=metric(pi,pool['cal'])[0]
                grid.append(dict(arm=arm,iteration=i,scale=x,kl=val,target=target))
                best=min(best,(abs(target-val),x,val))
                if val>target:upper=x
                else:lower=x
        _,x,val=best;ad.scale(x)
        assert metric(pi,pool['cal'])[0]==val and abs(val-target)<=.2*target,(arm,target,val)
        for m in train:
            kl,nll=metric(pi,pool[m])
            cross.append(dict(arm=arm,source=m,kl=kl,before=before[m],after=nll))
        f=root/(arm+'.pt')
        if not f.exists():
            tmp=f.with_suffix('.part');assert not tmp.exists()
            torch.save(r['vals'],tmp);tmp.replace(f)
        assert all(torch.equal(a,b) for a,b in zip(r['vals'],torch.load(f,map_location='cpu',weights_only=True)))
        change=sum(float(torch.linalg.matrix_norm(u.b.detach()@u.a.detach()).square()) for _,_,u in ad.mods)**.5*x
        rows.append(dict(arm=arm,init_seed=14012027,order_seed=seed+1,params=131072,steps=48,frames=192,raw_kl=r['raw'],target=target,
            scale=x,cal_kl=val,raw_parameter_delta=r['change'],effective_matrix_norm=change,sha256=sha(f)))
        print('scaled',arm,x,val,flush=True);ad.remove()
    if grid:fixed(root/'scales.csv',grid)
    fixed(root/'cross.csv',cross);fixed(root/'fits.csv',rows)
    for r in rows:
        ad=install(pi,r['arm']);assert metric(pi,pool['cal'])[0]==r['cal_kl'];ad.remove()
    assert metric(pi,pool['cal'])[0]==0
    print('verified renew fits 1',sha(root/'fits.csv'),'peak',torch.cuda.max_memory_allocated(),'seconds',time.monotonic()-begin,flush=True)
if __name__=='__main__':fit()
