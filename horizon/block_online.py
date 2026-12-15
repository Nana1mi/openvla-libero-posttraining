"""Last-block residuals at each generated prefix, leaving native KV caches intact."""
import os,sys
from pathlib import Path
import torch
from block31 import root,initial,frozen,replay,read,save,sha
from block_verify import files,names,locations,merged
from block_data import table,batches,tasks
from block_capture import verify_batch


def params(device):
    rows=read(root/'matched.csv');assert [r['arm'] for r in rows]==names[1:]
    assert max(float(r['kl']) for r in rows)-min(float(r['kl']) for r in rows)<1e-7
    pars={};scales={}
    for loc in locations:
        for name,p,r in files(loc):
            row=rows[names.index(name)-1];assert row['sha256']==r['sha256']
            pars[name]={k:v.to(device) for k,v in p.items()};scales[name]=float(row['scale'])
            assert 0<scales[name]<=1 and 0<float(row['kl'])<=.0060001
    return pars,scales


class Decoder:
    def __init__(self,w,par,scales):
        self.w=w;self.par=par;self.scales=scales;self.parts=[];self.saved=[];self.j=0
        self.handles=[];self.shadow=False

    def install(self,pi):
        layer=pi.lm.model.layers[-1]
        self.modules=[layer.input_layernorm,layer.self_attn.o_proj,pi.lm.lm_head]
        assert not self.handles
        for m in self.modules:self.handles.append(m.register_forward_hook(self.hook))

    def close(self):
        for h in self.handles:h.remove()
        self.handles=[]

    def adjust(self,r,a,h,z):
        assert len(z)%len(names)==0 and z.shape[1]==256
        out=z.clone()
        for i,name in enumerate(names[1:],1):
            ix=slice(i,None,len(names));p=self.par[name]
            if 'a' in p:d=(h[ix]@p['a'].T)@p['b'].T
            else:d=replay(r[ix],a[ix],self.w,p)-replay(r[ix],a[ix],self.w)
            out[ix]+=self.scales[name]*d
        return out

    def hook(self,m,args,out):
        assert self.j<7 and m is self.modules[len(self.parts)]
        x,=args
        if len(self.parts)<2:
            assert x.ndim==3 and x.shape[-1]==4096
            self.parts.append(x[:,-1].clone());return
        r,a=self.parts;self.parts=[];self.j+=1
        assert r.shape==a.shape==x.shape==(len(out),4096)
        z=out[:,31744:32000].float()
        if self.shadow:
            assert len(x)==16
            ix=torch.arange(20,device=x.device)%16
            changed=self.adjust(r[ix].float(),a[ix].float(),x[ix].float(),z[ix])
            self.saved.append((r,a,changed));return
        new=out.float().clone()
        new[:,31744:32000]=self.adjust(r.float(),a.float(),x.float(),z)
        return new

    def act(self,native,*args,**kwargs):
        assert not self.parts and not self.saved
        self.j=0;out=native(*args,**kwargs)
        assert self.j==7 and not self.parts
        return out


def compare(hook,b,changed):
    err=[]
    for i,name in enumerate(names):
        ix=torch.arange(i,20,len(names),device=b['z'].device)%len(b['z'])
        base=b['z'][ix];actual=changed[i::len(names)]
        if i==0:assert torch.equal(actual,base);continue
        data={k:v[ix] for k,v in b.items()};data['weights']=hook.w
        expected=base+hook.scales[name]*merged(data,hook.par[name])
        err.append(float((actual-expected).abs().max()))
    assert max(err)<.001,err
    return err


@torch.inference_mode()
def shadow(pi,hook):
    hook.shadow=True;results=[];manifest=read(root/'expand/index.csv')
    for j,b in enumerate(batches(table('expand'))):
        if b['step']!=0:continue
        k=b['task'];pi.ids=pi.prompt(tasks[k][1]);assert len(b['live'])==16
        _,ids,_,z,h=hook.act(pi.act,b['rgb'],b['u'])
        r,a,changed=[torch.stack(xs,1) for xs in zip(*hook.saved)];hook.saved=[]
        page=dict(residual=r.cpu(),attention=a.cpu());verify_batch(b,page,ids,h,z)
        f=root/'expand/cache'/f'{j:04d}.pt';assert sha(f)==manifest[j]['sha256']
        logged=torch.load(f,map_location='cpu',weights_only=True)
        for key in page:assert torch.equal(logged[key],page[key])
        sample={key:v.cuda().float() for key,v in logged.items()}
        sample.update({key:torch.as_tensor(b[key],device='cuda',dtype=torch.float32) for key in ('z','h')})
        err=compare(hook,sample,changed)
        results.append(dict(task=k,page=j,matched=sha(root/'matched.csv'),**dict(zip(names[1:],err))))
        print('shadow',results[-1],flush=True)
    assert [r['task'] for r in results]==list(range(4));hook.shadow=False
    path=root/'shadow.csv'
    if path.exists():assert read(path)==[{k:str(v) for k,v in r.items()} for r in results]
    else:save(path,results)


@torch.inference_mode()
def unit():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
    torch.manual_seed(11937);par={name:p for name,p,_ in files('rows')}
    for name in names[3:]:
        p=initial()
        for k in ('ob','downb'):p[k].normal_(std=.002)
        par[name]=p
    w=frozen();hook=Decoder(w,par,{n:i/5 for i,n in enumerate(names[1:],1)})
    mods=[torch.nn.Identity() for _ in range(3)];hook.modules=mods
    b={k:torch.randn(20,7,4096).bfloat16() for k in ('residual','attention','h')}
    logits=torch.randn(20,7,32064).bfloat16();b['z']=logits[:,:,31744:32000]
    for x in [*b.values(),logits]:x[16:]=x[:4]
    def step():
        result=[]
        for j in range(7):
            for k,m in zip(('residual','attention'),mods):hook.hook(m,(b[k][:,j:j+1],),None)
            result.append(hook.hook(mods[-1],(b['h'][:,j],),logits[:,j]))
        return torch.stack(result,1)
    y=hook.act(step)
    for ix in (slice(None,31744),slice(32000,None)):assert torch.equal(y[:,:,ix],logits[:,:,ix].float())
    ref={k:v[:16].float() for k,v in b.items()}
    print('passed synthetic online routing',compare(hook,ref,y[:,:,31744:32000]))
    try:compare(hook,ref,y.roll(1,0)[:,:,31744:32000])
    except AssertionError:pass
    else:raise AssertionError('wrong routing accepted')


if __name__=='__main__':
    assert sys.argv[1:]==['--check'];unit()
