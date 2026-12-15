"""Cross-check group labels, logit changes and per-trajectory objectives."""
import os,sys
from pathlib import Path
import torch
from block_fit import root, methods, batch, delta, uuid, read, save, sha

locations=['rows','internal']
names=['base']+[loc+'_'+m for loc in locations for m in methods]


def files(loc):
    folder=root/loc;index=folder/'updates.csv'
    if loc=='rows':assert sha(index)=='073fa6299b7c8dfde7e11642e2bf69bbceefea0117158e186c00f08459d28bdf'
    for r in read(folder/'source.csv'):assert sha(Path(r['path']))==r['sha256']
    rows=read(index);assert [r['method'] for r in rows]==methods
    for row in rows:
        method=row['method'];ck=folder/(method+'.pt');log=folder/(method+'.csv')
        assert sha(ck)==row['sha256'] and sha(log)==row['trace'] and row['location']==loc
        trace=read(log);assert [int(r['step']) for r in trace]==list(range(65))
        assert trace[-1]['trust']==row['raw_kl'] and trace[-1]['loss']==row['raw_loss']
        assert int(row['seed'])==528718 and float(row['lr'])==.0005 and int(row['steps'])==64
        par=torch.load(ck,map_location='cpu',weights_only=True)
        assert all(torch.isfinite(t).all() for t in par.values())
        assert sum(t.numel() for t in par.values())==int(row['params'])
        yield loc+'_'+method,par,row


def objective(b):
    counts=torch.bincount(b['traj'].long());assert len(counts)==64
    ix=torch.arange(64,device=counts.device).repeat_interleave(counts)
    assert torch.equal(ix,b['traj'])
    labels=b['y'][counts.cumsum(0)-1].double();assert torch.equal(labels[ix],b['y'])
    rate=labels.view(16,4).mean(1).repeat_interleave(4)
    a=(labels-rate)/((rate*(1-rate)).sqrt()+1e-8)
    torch.testing.assert_close(a[ix],b['adv'].double(),rtol=1e-6,atol=1e-7)
    w=(1./(64*counts.double()))[ix];torch.testing.assert_close(w,b['w'].double(),rtol=1e-6,atol=0)
    z=b['z'].double();p=z.softmax(-1);ids=b['ids'].long().unsqueeze(-1)-31744
    old=(z.gather(-1,ids).squeeze(-1)-z.logsumexp(-1))
    def avg(x):return (x*w[:,None]).sum()/7
    def evaluate(d,method,kl_only=False):
        normalizer=(p*d.exp()).sum(-1).log()
        kl=avg(normalizer-(p*d).sum(-1)).item()
        if kl_only:return kl
        change=d.gather(-1,ids).squeeze(-1)-normalizer
        if method=='sft':loss=-avg((old+change)*labels[ix,None])/labels.mean()
        else:
            adv=a[ix,None];ratio=change.exp()
            clipped=torch.where(adv>0,ratio.clamp_max(1.2),ratio.clamp_min(.8))
            loss=-avg(adv*clipped)
        tv=avg((p-(z+d).softmax(-1)).abs().sum(-1)/2)
        return kl,loss.item(),tv.item()
    return evaluate


def merged(b,par):
    if 'a' in par:return b['h']@(par['b']@par['a']).T
    w=b['weights']
    def f(tuned):
        def lin(x,k):
            weight=w[k]+par[k+'b']@par[k+'a'] if tuned else w[k]
            return torch.nn.functional.linear(x,weight)
        def norm(x,k):return x/(x.square().mean(-1,keepdim=True)+1e-6).sqrt()*w[k]
        x=b['residual']+lin(b['attention'],'o');u=norm(x,'norm');g=u@w['gate'].T
        y=lin(g.sigmoid()*g*(u@w['up'].T),'down')
        return norm(x+y,'final')@w['head'].T
    return f(True)-f(False)


@torch.no_grad()
def verify(both):
    assert os.environ['CUDA_VISIBLE_DEVICES']==(uuid if both else '-1')
    b=batch('cuda' if both else 'cpu');device=b['w'].device
    if both:
        from block_cache import attach
        attach(b)
    evaluate=objective(b);updates={};stats=[]
    for loc in locations[:1+int(both)]:
        for name,par,r in files(loc):
            par={k:v.to(device) for k,v in par.items()};method=r['method']
            diff=delta(b,par);err=(diff-merged(b,par)).abs().max().item()
            assert err<.001,err
            d=diff.double();kl,loss,tv=evaluate(d,method)
            assert abs(kl-float(r['raw_kl']))<2e-6 and abs(loss-float(r['raw_loss']))<2e-6
            updates[name]=(method,d,kl,loss,tv,r['sha256'],err)
    target=min([.006]+[v[2] for v in updates.values()]);assert target>1e-6
    for name,(method,d,raw,task,tv0,digest,err) in updates.items():
        lo,hi=0.,1.
        if raw<=target:lo=1.
        else:
            for _ in range(24):
                m=(lo+hi)/2
                if evaluate(m*d,method,True)>target:hi=m
                else:lo=m
        kl,loss,tv=evaluate(lo*d,method)
        assert abs(kl-target)<1e-7 and 0<kl<=.0060001
        stats.append(dict(arm=name,sha256=digest,scale=lo,kl=kl,loss=loss,tv=tv,
                          raw_kl=raw,raw_loss=task,raw_tv=tv0,merged_error=err))
        print(stats[-1],flush=True)
    path=root/('matched.csv' if both else 'rows_valid.csv')
    if path.exists():assert read(path)==[{k:str(v) for k,v in row.items()} for row in stats]
    else:save(path,stats)
    print('verified',len(stats),sha(path))


if __name__=='__main__':
    assert sys.argv[1:] in (['--rows'],['--both'])
    verify(sys.argv[1]=='--both')
