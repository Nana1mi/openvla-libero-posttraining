"""OpenVLA: frozen 28-layer prefix, live Q/V residuals in the last four layers."""
import os,sys,time,math,random
from pathlib import Path
import torch
import numpy as np
from transport_render import out,design,path,uuid,sha,read,save,fixed,audit,prepare
from policy import Native,lo,hi
seed=14012027
train=['plate','home']
def inputs(create):
    prepare(False);audit()
    files=['transport_fit.py','transport/index.csv','transport/render_inputs.csv','transport_protocol.md','transport_render.py','start_transport.sh']
    fixed(out/'fit_inputs.csv',[dict(path=f,sha256=sha(Path('horizon')/f)) for f in files],create)
    print('fit inputs',sha(out/'fit_inputs.csv'))
class Update(torch.nn.Module):
    def __init__(self,base):
        super().__init__();self.base=base
        assert tuple(base.weight.shape)==(4096,4096) and not base.weight.requires_grad
        self.a=torch.nn.Parameter(torch.empty(2,4096,device=base.weight.device,dtype=torch.float32))
        torch.nn.init.kaiming_uniform_(self.a,a=math.sqrt(5))
        self.b=torch.nn.Parameter(torch.zeros(4096,2,device=base.weight.device,dtype=torch.float32))
        self.scale=1.
    def forward(self,x):
        return self.base(x)+(((x.float()@self.a.T)@self.b.T)*self.scale).to(x.dtype)
class Adapter:
    def __init__(self,pi):
        torch.manual_seed(seed)
        self.mods=[]
        for layer in pi.lm.model.layers[28:]:
            for name in ('q_proj','v_proj'):
                m=layer.self_attn;u=Update(getattr(m,name))
                setattr(m,name,u);self.mods.append((m,name,u))
        self.par=[p for _,_,u in self.mods for p in (u.a,u.b)]
        assert len(self.mods)==8 and sum(p.numel() for p in self.par)==131072
        assert {id(p) for p in self.par}=={id(p) for p in pi.model.parameters() if p.requires_grad}
    def scale(self,x):
        for _,_,u in self.mods:u.scale=float(x)
    def values(self):return [p.detach().cpu().clone() for p in self.par]
    @torch.no_grad()
    def copy(self,values):
        assert len(values)==len(self.par)
        for p,v in zip(self.par,values):
            assert p.shape==v.shape and torch.isfinite(v).all()
            p.copy_(v)
    def remove(self):
        for m,name,u in self.mods:setattr(m,name,u.base)

def logits(pi,x):
    pos=torch.arange(x.shape[1],device=x.device)
    mask=pi.lm.model._update_causal_mask(None,x,pos,0)
    for layer in pi.lm.model.layers[28:]:
        x=layer(x,attention_mask=mask,position_ids=pos[None],cache_position=pos,use_cache=False)[0]
    return pi.lm.lm_head(pi.lm.model.norm(x)[:,-7:])[:,:,lo:hi].float()
def loss(z,y):return -z.log_softmax(-1).gather(-1,y[...,None]).mean()
@torch.no_grad()
def cache(pi):
    pool={}
    for r in design():
        key=(r['phase'],r['task'])
        with np.load(path(r),allow_pickle=False) as v:
            pix=pi.pixels(v['rgb']);y=torch.tensor(v['ids'],device='cuda',dtype=torch.long)
            prompt=pi.prompt(str(v['text']))
            assert np.array_equal(prompt.cpu().numpy(),v['prompt'])
            for start in range(0,len(y),4):
                target=y[start:start+4]
                emb=torch.cat((pi.embed(pix[start:start+4],prompt),pi.lm.model.embed_tokens(target[:,:6])),1)
                ret=pi.lm.model(inputs_embeds=emb,use_cache=False,output_hidden_states=True,return_dict=True)
                h=ret.hidden_states[28].clone()
                z=pi.lm.lm_head(ret.last_hidden_state[:,-7:])[:,:,lo:hi].float().contiguous()
                replay=logits(pi,h)
                if not pool:print('backend',type(pi.lm.model.layers[28].self_attn).__name__,'cache max error',float((z-replay).abs().max()))
                assert torch.equal(z,replay),float((z-replay).abs().max())
                pool.setdefault(key,[]).append((h,target-lo,z))
                del ret
        print('cached',key,r['seed'],flush=True)
    for k in (2,3):
        for a in train+['cal']:
            pool[a,k]=tuple(torch.cat(v,0) for v in zip(*pool[a,k]))
        assert torch.equal(pool['plate',k][1],pool['home',k][1])
        assert len(pool['cal',k][0])==16 and len(pool['plate',k][0])==48
    return pool
@torch.no_grad()
def metric(pi,pool,kind):
    kl=[];nll=[]
    for k in (2,3):
        h,y,z=pool[kind,k]
        for j in range(0,len(y),4):
            old=z[j:j+4].double().log_softmax(-1)
            v=logits(pi,h[j:j+4])
            kl.append((old.exp()*(old-v.double().log_softmax(-1))).sum(-1).mean())
            nll.append(loss(v,y[j:j+4]))
    a=float(torch.stack(kl).mean());b=float(torch.stack(nll).mean())
    assert a>=-1e-13 and math.isfinite(a) and math.isfinite(b)
    return a,b
def batches():
    rnd=random.Random(seed);result=[]
    for epoch in range(2):
        order=[list(range(48)),list(range(48))]
        for o in order:rnd.shuffle(o)
        for j in range(0,48,4):
            for i in range(2):result.append((i+2,order[i][j:j+4]))
    assert len(result)==48
    return result
def learn(pi,pool,kind,test):
    mod=Adapter(pi);original=mod.values()
    assert metric(pi,pool,'cal')[0]==0
    assert all(np.array_equal(v,u) for v,u in zip(test(),test.ref))
    opt=torch.optim.AdamW(mod.par,lr=.0005,weight_decay=0.)
    before=metric(pi,pool,kind)[1];trace=[]
    for t,(k,idx) in enumerate(batches(),1):
        h,y,_=pool[kind,k];opt.zero_grad(set_to_none=True)
        nll=loss(logits(pi,h[idx]),y[idx])
        assert torch.isfinite(nll)
        nll.backward()
        grad=torch.nn.utils.clip_grad_norm_(mod.par,1.,error_if_nonfinite=True)
        assert float(grad)>0 and all(p.grad is not None for p in mod.par)
        if t in (1,2,48):
            assert all(bool(u.b.grad.any()) and bool(u.a.grad.any())==(t>1) for _,_,u in mod.mods)
            assert all(p.grad is None for p in pi.model.parameters() if not p.requires_grad)
        trace.append(dict(arm=kind,step=t,task=k,indices=' '.join(map(str,idx)),nll=float(nll.detach()),norm=float(grad)))
        opt.step()
        if t%12==0:print('trained',kind,t,trace[-1]['nll'],flush=True)
    vals=mod.values();assert all(not torch.equal(a,b) for a,b in zip(vals,original))
    raw=metric(pi,pool,'cal')[0]
    print('unscaled',kind,raw,before,metric(pi,pool,kind)[1],flush=True)
    mod.remove()
    assert metric(pi,pool,'cal')[0]==0
    return dict(raw=raw,vals=vals,before=before,trace=trace,change=sum(float((a-b).square().sum()) for a,b in zip(vals,original))**.5)

def testfn(pi):
    with np.load(path(design()[0]),allow_pickle=False) as x:
        imgs=x['rgb'][:4].copy();pi.ids=pi.prompt(str(x['text']))
    u=np.random.default_rng(seed).random((4,7))
    def check():
        a,ids,_,z,_=pi.act(imgs,u);return a,ids,z
    check.ref=check()
    return check
def install(pi,arm):
    row,=[r for r in read(out/'fits.csv') if r['arm']==arm]
    f=out/(arm+'.pt');assert sha(f)==row['sha256']
    ad=Adapter(pi);ad.copy(torch.load(f,map_location='cpu',weights_only=True))
    ad.scale(float(row['scale']))
    return ad
def fit():
    assert not (out/'fits.csv').exists()
    begin=time.monotonic();pi=Native();test=testfn(pi);pool=cache(pi)
    data={k:learn(pi,pool,k,test) for k in train}
    assert all(a['indices']==b['indices'] for a,b in zip(data['plate']['trace'],data['home']['trace']))
    fixed(out/'updates.csv',data['plate']['trace']+data['home']['trace'],True)
    target=min(.01,*(data[k]['raw'] for k in train))
    assert target>=1e-5, target
    rows=[];grid=[]
    for arm in train:
        r=data[arm];ad=Adapter(pi);ad.copy(r['vals'])
        lower=0.;upper=1.;best=(abs(target-r['raw']),1.,r['raw'])
        for i in range(14):
            x=(lower+upper)/2;ad.scale(x);val=metric(pi,pool,'cal')[0]
            grid.append(dict(arm=arm,iteration=i,scale=x,kl=val,target=target))
            best=min(best,(abs(target-val),x,val))
            if val>target:upper=x
            else:lower=x
        _,x,val=best;ad.scale(x)
        assert metric(pi,pool,'cal')[0]==val and abs(val-target)<=target*.2,(arm,target,val)
        within=metric(pi,pool,arm);other=metric(pi,pool,'plate' if arm=='home' else 'home')
        f=out/(arm+'.pt')
        if not f.exists():
            tmp=f.with_suffix('.part');assert not tmp.exists()
            torch.save(r['vals'],tmp);tmp.replace(f)
        assert all(torch.equal(a,b) for a,b in zip(r['vals'],torch.load(f,map_location='cpu',weights_only=True)))
        row=dict(arm=arm,seed=seed,params=131072,steps=48,frames=96,raw_kl=r['raw'],target=target,scale=x,
                 cal_kl=val,raw_parameter_delta=r['change'],before=r['before'],after=within[1],train_kl=within[0],
                 paired_after=other[1],paired_kl=other[0],sha256=sha(f))
        rows.append(row);print(row,flush=True);ad.remove()
    fixed(out/'scales.csv',grid,True);fixed(out/'fits.csv',rows,True)
    for arm,row in zip(train,rows):
        ad=install(pi,arm)
        assert metric(pi,pool,'cal')[0]==row['cal_kl']
        ad.remove()
    assert all(np.array_equal(v,u) for v,u in zip(test(),test.ref))
    print('verified internal fits',len(rows),sha(out/'fits.csv'),'peak alloc',torch.cuda.max_memory_allocated(),'seconds',time.monotonic()-begin,flush=True)
if __name__=='__main__':
    assert sys.argv[1:] in (['--prepare'],['--run'])
    assert os.environ['CUDA_VISIBLE_DEVICES']==(uuid if sys.argv[1]=='--run' else '-1')
    inputs(sys.argv[1]=='--prepare')
    if sys.argv[1]=='--run':fit()
