"""Controls for common action-frequency shifts in fixed-prefix teacher distillation."""
from pathlib import Path
import time
import torch
import numpy as np
import curve
from verify import read,save,sha

root=Path('horizon/marginal')

def kl(a,b,w):
    return (w[:,None]*((a-b)*a.exp()).sum(-1)).sum(0)

def refine(s,goal,w,b):
    # Solve the convex dual only for poorly connected, slow IPF columns.
    x=b.log()
    for step in range(100):
        p=(s+x).log_softmax(-1).exp();got=w@p;g=got-goal
        if float(g.abs().sum())<1e-10:break
        # Hessian-vector product of the weighted row log partition functions.
        def hv(v):return (got+1e-13)*v-(w*(p@v))@p
        d=torch.zeros_like(x);r=-g;v=r/(got+1e-13);rv=r@v
        for _ in range(128):
            a=hv(v);alpha=rv/(v@a);d=d+alpha*v;r=r-alpha*a
            if float(r.norm())<1e-13:break
            z=r/(got+1e-13);new=r@z;v=z+(new/rv)*v;rv=new
        assert torch.isfinite(d).all() and float(g@d)<0
        for k in range(50):
            delta=d*(.5**k)
            diff=w@torch.logsumexp((s+x).log_softmax(-1)+delta,-1)-goal@delta
            if float(diff)<=float(1e-4*(g@delta))+1e-15:break
        else:raise ArithmeticError('dual step did not decrease objective')
        x=x+delta;x=x-x.mean()
    return x,step

@torch.no_grad()
def project(source,reference,w):
    # For each dimension, preserve source odds ratios across frames, but
    # match the weighted token histogram of reference. No gradients through IPF.
    assert source.ndim==3 and source.shape==reference.shape and w.shape==(len(source),)
    assert (w>0).all() and abs(w.sum()-1)<1e-10
    rows=[];output=[];bias=[]
    for j in range(source.shape[1]):
        s=source[:,j];r=reference[:,j];a=s.exp();goal=w@r.exp()
        assert a.min()>0 and goal.min()>0
        b=torch.ones_like(goal)
        for it in range(20001):
            p=a*b;p=p/p.sum(-1,keepdim=True);got=w@p
            err=(goal-got).abs().sum().item()
            if err<1e-10:break
            b=b*(goal/got);b=b/b.max()
        tilt=b.log();newton=0
        if err>=1e-10:
            tilt,newton=refine(s,goal,w,b);p=(s+tilt).log_softmax(-1).exp()
            err=(goal-w@p).abs().sum().item()
        assert err<1e-10,(j,it,err)
        tilt-=tilt.mean();lp=(s+tilt).log_softmax(-1)
        torch.testing.assert_close(p,lp.exp(),atol=1e-12,rtol=1e-12)
        output.append(lp);bias.append(tilt)
        rows.append(dict(dim=j,iterations=it,newton=newton,l1=err,max_offset=float(tilt.abs().max())))
    fit=torch.stack(output,1);bias=torch.stack(bias)
    total=kl(reference,source,w);shared=kl(fit,source,w);other=kl(reference,fit,w)
    assert torch.isfinite(fit).all() and not fit.requires_grad
    torch.testing.assert_close(total,shared+other,atol=1e-8,rtol=1e-8)
    for j,row in enumerate(rows):
        row.update(total=float(total[j]),shared=float(shared[j]),other=float(other[j]))
    return fit,bias,rows

def check():
    w=torch.tensor([.25,.25,.50],dtype=torch.float64)
    old=torch.tensor([[-3.,1.,0.],[2.,-3.,-1.],[0.,0.,-2.]],dtype=torch.float64)[:,None].log_softmax(-1)
    shifted=(old+torch.tensor([1.,-1.,0.])).log_softmax(-1)
    for s,t in [(old,shifted),(shifted,old),(old,old)]:
        fit,b,_=project(s,t,w);torch.testing.assert_close(fit,t,atol=1e-8,rtol=0)
        torch.testing.assert_close((s+b).log_softmax(-1),t,atol=1e-8,rtol=0)
        direct,_=refine(s[:,0],w@t[:,0].exp(),w,torch.ones_like(b[0]))
        torch.testing.assert_close((s+direct).log_softmax(-1),t,atol=1e-8,rtol=0)
    perm=old[[1,0,2]]
    fit,_,rows=project(old,perm,w);torch.testing.assert_close(fit,old)
    assert rows[0]['shared']<1e-10 and rows[0]['other']>.1
    print('passed identity, pure bias, inverse shift, equal-marginal frame exchange',flush=True)

def subset(seq):
    batch={k:torch.tensor(np.concatenate([r[k] for r in seq]),dtype=torch.float32) for k in seq[0]}
    batch['w']/=len(seq)
    return batch

def main():
    check();ck=root/'ck';ck.mkdir(parents=True,exist_ok=True);curve.root=root
    seq=curve.select();assert sha(root/'selection.csv')=='35a4afe3972aace6d0f87e5c1e1b2ca029f197a5f5e76f7fd382925900946759'
    table=Path('horizon/complement/updates.csv')
    assert sha(table)=='113064331cfab9d2d383be7df7dcd25f682510eaae0f8b426d1cf6f14a131f6f'
    heads={};metrics=[];diagnostics=[];subsets={};offsets={}
    for tag,part in [('A',seq[:4]),('B',seq[4:])]:
        batch=subset(part);subsets[tag]=batch
        old=batch['z'].double().log_softmax(-1);teacher=batch['pos'].double().log_softmax(-1)
        w=batch['w'].double();w=w/w.sum()
        ref,=[r for r in read(table) if r['arm']==tag+'_fwd4'];path=Path(ref['path']);assert sha(path)==ref['sha256']
        heads[tag+'_full']=torch.load(path,map_location='cpu',weights_only=True)
        for name,s,r in [('shared',old,teacher),('balanced',teacher,old)]:
            start=time.monotonic();q,tilt,rows=project(s,r,w);elapsed=time.monotonic()-start
            arm=tag+'_'+name;offsets[arm]=tilt.numpy();diagnostics.extend(dict(arm=arm,**m) for m in rows)
            print(arm,'projection',elapsed,'s','iterations',[m['iterations'] for m in rows],flush=True)
            head,metric=curve.train(dict(batch,pos=q.float()),'fwd',arm);heads[arm]=head
            f=ck/f'{arm}.pt'
            if f.exists():torch.testing.assert_close(head,torch.load(f,map_location='cpu',weights_only=True),rtol=0,atol=0)
            else:
                tmp=f.with_suffix('.part');torch.save(head,tmp);tmp.replace(f)
            metric.update(path=str(f),sha256=sha(f),projection_seconds=elapsed);metrics.append(metric)
    save(root/'updates.csv',metrics);save(root/'decomposition.csv',diagnostics)
    np.savez(root/'offsets.npz',**offsets)
    results=[]
    for arm,head in heads.items():
        for tag,batch in subsets.items():
            z=batch['z'].double();p=z.log_softmax(-1);q=batch['pos'].double().log_softmax(-1)
            h=batch['h'];w=batch['w'].double();w=w/w.sum()
            new=(z+(h@head.T).double()).log_softmax(-1)
            shifted=(z+torch.tensor(offsets[arm[:2]+'shared'])).log_softmax(-1)
            gain=lambda lp:float((kl(q,p,w)-kl(q,lp,w)).mean())
            results.append(dict(arm=arm,subset=tag,split='same' if arm[0]==tag else 'other',
                                teacher_kl_gain=gain(new),old_kl=float(kl(p,new,w).mean()),
                                raw_shared_gain=gain(shifted)))
    save(root/'crossfit.csv',results)
    for m in results:
        if m['split']=='other':print(m)

if __name__=='__main__':main()
