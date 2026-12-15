"""Replay the last Llama block after its attention, preserving zero-update logits."""
import json, math, os, time
from pathlib import Path
import torch
from safetensors import safe_open
from verify import save, read, sha

root = Path('horizon/block31')
model = Path('native/model')
rank = 6
seed = 528718
eps = 1e-6


def frozen():
    index = json.loads((model/'model.safetensors.index.json').read_text())['weight_map']
    prefix = 'language_model.model.layers.31.'
    names = {k:prefix+v+'.weight' for k,v in dict(o='self_attn.o_proj', norm='post_attention_layernorm',
             up='mlp.up_proj',gate='mlp.gate_proj',down='mlp.down_proj').items()}
    names.update(final='language_model.model.norm.weight', head='language_model.lm_head.weight')
    params = {}
    for k,name in names.items():
        with safe_open(str(model/index[name]),framework='pt') as f:
            w=f.get_tensor(name)
            if k=='head':w=w[31744:32000]
            params[k]=w.float()
    assert params['o'].shape==(4096,4096) and params['norm'].shape==params['final'].shape==(4096,)
    assert params['up'].shape==params['gate'].shape==(11008,4096)
    assert params['down'].shape==(4096,11008) and params['head'].shape==(256,4096)
    return params


def initial():
    rng=torch.Generator().manual_seed(seed); pars={}
    for name,n in [('o',4096),('down',11008)]:
        a=torch.empty(rank,n)
        torch.nn.init.kaiming_uniform_(a,a=math.sqrt(5),generator=rng)
        pars[name+'a']=a.requires_grad_()
        pars[name+'b']=torch.zeros(4096,rank,requires_grad=True)
    return pars


def replay(residual,attention,w,par=None):
    def layer(x,k):
        out=x@w[k].T
        if par is not None and k+'a' in par:
            out=out+(x@par[k+'a'].T)@par[k+'b'].T
        return out
    def norm(x,k):return x*torch.rsqrt(x.square().mean(-1,keepdim=True)+eps)*w[k]
    x=residual+layer(attention,'o'); y=norm(x,'norm')
    act=torch.nn.functional.silu(layer(y,'gate'))*layer(y,'up')
    return layer(norm(x+layer(act,'down'),'final'),'head')


def anchored(residual,attention,z,w,par):
    with torch.no_grad():base=replay(residual,attention,w)
    return z+(replay(residual,attention,w,par)-base)


def check():
    # Arithmetic unit test only. Inputs are not observations from a rollout.
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1' and torch.get_num_threads()<=2
    torch.manual_seed(120351);w=frozen();par=initial()
    r=torch.randn(2,7,4096)*.2; att=torch.randn_like(r)*.05; z=torch.randn(2,7,256)
    label=torch.randn_like(z); n=sum(a.numel() for a in par.values())
    assert n==139776
    null=anchored(r,att,z,w,par)
    assert torch.equal(null,z)
    (null*label).mean().backward()
    for k,a in par.items():
        assert torch.isfinite(a.grad).all() and bool(a.grad.any())==k.endswith('b')
        a.grad=None
    with torch.no_grad():
        for k in ('ob','downb'):par[k].normal_(mean=0,std=.002)
    # Independent double-precision reference on small vectors; form full
    # merged projections only for the forward pass, then compare directional
    # derivatives via central differences (no dense weight gradients).
    def reference(factors):
        def norm(x,key):return (x/(x.square().sum(-1,keepdim=True)/4096+eps).sqrt())*w[key].double()
        def merged(k):return w[k].double()+factors[k+'b']@factors[k+'a']
        x=r.double()+att.double()@merged('o').T;y=norm(x,'norm')
        h=y@w['gate'].double().T
        a=h*h.sigmoid()*(y@w['up'].double().T)
        return norm(x+a@merged('down').T,'final')@w['head'].double().T
    start=time.monotonic();pred=replay(r,att,w,par)
    (pred*label).mean().backward()
    with torch.no_grad():
        orig={k:v.double() for k,v in par.items()}
        ref=reference(orig);err=float((pred.double()-ref).abs().max())
        torch.testing.assert_close(pred.double(),ref,atol=5e-5,rtol=5e-5)
        rows=[]
        for k,a in par.items():
            direction=a.grad.double()/a.grad.double().norm()
            def val(d):return float((reference({**orig,k:orig[k]+d*direction})*label).mean())
            step=1e-5;numeric=(val(step)-val(-step))/(2*step)
            analytic=float((direction*a.grad).sum());relative=abs(analytic-numeric)/abs(analytic)
            assert relative<2e-4 and analytic>0
            rows.append(dict(factor=k,rank=rank,params=n,max_output_error=err,analytic=analytic,
                             numeric=numeric,relative_error=relative,inputs='synthetic',code=sha(Path(__file__))))
            print(k,analytic,numeric,relative,flush=True)
    root.mkdir(exist_ok=True);path=root/'unit.csv'
    if path.exists():assert read(path)==[{k:str(v) for k,v in row.items()} for row in rows]
    else:save(path,rows)
    print('verified synthetic last block',n,err,time.monotonic()-start,sha(path))


if __name__=='__main__':check()
