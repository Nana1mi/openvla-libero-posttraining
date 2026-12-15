"""Linear vs nonlinear final action adapters; no change inside the transformer."""
import os,time,sys,math
from pathlib import Path
import torch
from coverage_probe import load,sets,kl
from verify import read,save,sha

root=Path('horizon/readout')
methods=('sft','soft_success','opsd')
init=470271
rank=32


def dataset(which):
    samples=[];keys=set()
    for s,k,local,d in load(sets[which]):
        keys.update(local);r=d['rep'].long();n=len(r)
        assert r.unique().tolist()==list(range(6))
        d.update(seed=torch.full((n,),s),task=torch.full((n,),k),w=1./torch.bincount(r)[r]/48)
        samples.append(d)
    b={key:torch.cat([d[key] for d in samples]) for key in samples[0]}
    for key in ('h','z','pos','w'):b[key]=b[key].float()
    assert not any(t.requires_grad for t in b.values()) and abs(float(b['w'].sum())-1)<1e-6
    assert b['ids'].min()>=31744 and b['ids'].max()<32000 and b['h'].shape[1:]==(7,4096)
    if which==0:assert len(b['w'])==960 and int(b['y'].sum())==736
    return b,keys


def initial():
    a=torch.empty(rank,4096)
    torch.nn.init.kaiming_uniform_(a,a=math.sqrt(5),generator=torch.Generator().manual_seed(init))
    return a.requires_grad_(),torch.zeros(256,rank,requires_grad=True)


def shift(h,kind,params):
    if kind=='full':return h@params['delta'].T
    v=h@params['a'].T
    if kind=='silu':v=torch.nn.functional.silu(v)
    else:assert kind=='lora'
    return v@params['b'].T


def fit(data,kind,method):
    start=time.monotonic();h=data['h'];z=data['z'];w=data['w'];y=data['y'].bool()
    pos=data['pos'].log_softmax(-1);old=z.log_softmax(-1);ids=(data['ids'].long()-31744)[...,None]
    mask=w if method=='opsd' else w*y
    mask=mask/mask.sum();a,b=initial();par=dict(a=a,b=b)
    opt=torch.optim.Adam([a,b],lr=5e-4);trace=[]
    for i in range(65):
        diff=shift(h,kind,par);lp=(z+diff).log_softmax(-1)
        per=-lp.gather(-1,ids).squeeze(-1).mean(1) if method=='sft' else kl(lp,pos)
        task=mask@per;trust=w@kl(old,lp);loss=task+.1*trust
        assert torch.isfinite(loss)
        trace.append(dict(step=i,task=float(task.detach()),kl=float(trust.detach()),
                          norm_a=float(a.detach().norm()),norm_b=float(b.detach().norm())))
        if i==64:break
        opt.zero_grad();loss.backward()
        if not i:assert not diff.any() and not a.grad.any() and b.grad.norm()>0
        opt.step()
    with torch.no_grad():
        def trust_at(s):return float(w@kl(old,(z+s*diff).log_softmax(-1)))
        lo=0.;hi=1.
        if trust_at(hi)<=.006:lo=1.
        else:
            for _ in range(19):
                m=(lo+hi)/2
                if trust_at(m)>.006:hi=m
                else:lo=m
        out=dict(a=a.detach(),b=b.detach()*lo)
        new=shift(h,kind,out);cur=(z+new).log_softmax(-1);actual=float(w@kl(old,cur))
        assert 0<actual<=.006001 and abs(actual-trust_at(lo))<1e-6
        if kind=='lora':torch.testing.assert_close(new,h@(out['b']@out['a']).T,atol=2e-4,rtol=1e-4)
        info=dict(init=init,rank=rank,params=a.numel()+b.numel(),lr=.0005,steps=64,scale=lo,kl=actual,
                  norm_a=float(a.norm()),norm_b=float(out['b'].norm()),seconds=time.monotonic()-start)
    return out,trace,info


def full_heads():
    p=Path('horizon/rep/weights.csv');assert sha(p)=='a29e438903592367c79f3a70a5b0a05a3566ba192881f5d916c14879721aebc4'
    heads={}
    for row in read(p):
        name=row['arm']
        if name in methods:
            ck=Path(row['path']);assert sha(ck)==row['sha256']
            heads['full_'+name]=dict(delta=torch.load(ck,map_location='cpu',weights_only=True))
    assert len(heads)==3
    return heads


def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1' and torch.get_num_threads()<=2
    root.mkdir(exist_ok=True);b,keys=dataset(0);heads=full_heads()
    files=[Path(__file__),Path('horizon/coverage_probe.py'),Path('horizon/rep/weights.csv')]+[s[1]/'manifest.csv' for s in sets]
    meta=[dict(path=str(p),sha256=sha(p)) for p in files]
    if (root/'source.csv').exists():assert read(root/'source.csv')==meta
    else:save(root/'source.csv',meta)
    p=root/'updates.csv';rows=read(p) if p.exists() else []
    plans=[(k,m) for k in ('lora','silu') for m in methods]
    assert [r['name'] for r in rows]==[k+'_'+m for k,m in plans[:len(rows)]]
    for i,(kind,method) in enumerate(plans):
        name=kind+'_'+method;ck=root/(name+'.pt');log=root/(name+'.csv')
        if i<len(rows):
            assert sha(ck)==rows[i]['sha256'] and sha(log)==rows[i]['trace'];continue
        assert not ck.exists() and not log.exists()
        params,trace,info=fit(b,kind,method)
        tmp=ck.with_suffix('.part');torch.save(params,tmp);tmp.replace(ck);save(log,trace)
        rows.append(dict(name=name,**info,sha256=sha(ck),trace=sha(log)));save(p,rows);print(rows[-1],flush=True)
    print('finished readout',len(rows),sha(p))


if __name__=='__main__':main()
