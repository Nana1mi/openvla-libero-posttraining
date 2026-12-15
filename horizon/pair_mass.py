"""Old-policy conditional expectations of likelihood ratios, kitchen training only."""
from pathlib import Path
import sys,time
import numpy as np
import torch
from verify import read, save, sha
from full_groups import prepare, full_episode

root=Path('horizon/pair_mass')
source=Path('horizon/expand/episodes.csv')
index='c16b1d7b5bbc901da54eb67d0e230ebfcdb7afa4b2eec3cc0eb57d631e403794'
arms=('adjacent','rank')


def partners(logits, ids, method):
    assert method in arms and logits.shape==(*ids.shape,256) and ids.shape[-1]==7
    assert np.isfinite(logits).all() and ids.min()>=0 and ids.max()<256
    if method=='rank':
        order=np.argsort(-logits,axis=-1,kind='stable')
        rank=np.take_along_axis(np.argsort(order,axis=-1),ids[...,None],axis=-1)[...,0]
    else:rank=ids
    # Two partitions: [0,1],[2,3]... and [0],[1,2],[3,4]...,[255].
    other=[]
    for offset in (0,1):
        partner=np.clip(((rank-offset)^1)+offset,0,255)
        if method=='rank':partner=np.take_along_axis(order,partner[...,None],axis=-1)[...,0]
        partner[:,6]=ids[:,6]
        other.append(partner)
    return np.stack(other,axis=-1)


def mass(lp,ids,other):
    single=lp.gather(-1,ids[...,None])
    pair=lp.gather(-1,other)
    # Duplicated singletons have the same factor two in numerator and denominator.
    return torch.logsumexp(torch.stack([single.expand_as(pair),pair]),0)


def test():
    rng=np.random.default_rng(92821)
    ids=np.tile(np.arange(256)[:,None],(1,7))
    logits=np.broadcast_to(rng.normal(size=(1,7,256)),(256,7,256)).copy()
    for a in arms:
        other=partners(logits,ids,a)
        for b in range(2):
            for d in range(7):
                v=other[:,d,b]
                np.testing.assert_array_equal(v[v],np.arange(256))
                assert (v==ids[:,d]).sum()==(256 if d==6 else b*2)
        old=torch.from_numpy(logits).log_softmax(-1)
        new=torch.from_numpy(np.broadcast_to(rng.normal(size=(1,7,256)),logits.shape).copy()).log_softmax(-1)
        other=torch.from_numpy(other);t=torch.from_numpy(ids)
        r=(mass(new,t,other)-mass(old,t,other)).exp().mean(-1)
        p=old.gather(-1,t[...,None]).squeeze(-1).exp()
        actual=(new-old).gather(-1,t[...,None]).squeeze(-1).exp()
        torch.testing.assert_close((p*r).sum(0),torch.ones(7,dtype=torch.float64),atol=1e-12,rtol=0)
        torch.testing.assert_close(actual[:,6],r[:,6])
        assert ((p*(r-1)**2).sum(0)<=(p*(actual-1)**2).sum(0)+1e-12).all()
    print('passed partitions, all endpoints, constant-reward expectation, second moment, gripper identity')


def train(data,method):
    start=time.monotonic()
    idx=data['ids'].astype(int)-31744
    other=torch.from_numpy(partners(data['z'].astype('d'),idx,method))
    ids=torch.from_numpy(idx)
    z,h,w,adv=[torch.as_tensor(data[k],dtype=torch.float32) for k in ('z','h','w','adv')]
    old=z.log_softmax(-1);den=mass(old,ids,other)
    delta=torch.zeros((256,4096),requires_grad=True)
    opt=torch.optim.Adam([delta],lr=1e-5)
    def pred(s):return (z+h@(delta.T*s)).log_softmax(-1)
    def divergence(q):return (w*(old.exp()*(old-q)).sum(-1).mean(1)).sum()
    logs=[]
    for step in range(65):
        q=pred(1.);kl=divergence(q)
        ratio=(mass(q,ids,other)-den).exp().mean(-1)
        loss=-(w*torch.minimum(ratio*adv[:,None],ratio.clamp(.8,1.2)*adv[:,None]).mean(1)).sum()
        obj=loss+.1*kl;assert torch.isfinite(obj)
        logs.append(dict(step=step,loss=float(loss.detach()),kl=float(kl.detach()),norm=delta.detach().norm().item()))
        if step==64:break
        opt.zero_grad();obj.backward()
        if not step:
            assert (ratio==1).all() and abs(loss.item())<1e-6
            grad=delta.grad.norm().item();assert grad>1e-7
        opt.step()
    with torch.no_grad():
        lo,hi=0.,1.
        if divergence(pred(hi))<=.006:lo=hi
        else:
            for _ in range(19):
                mid=(lo+hi)/2
                if divergence(pred(mid))>.006:hi=mid
                else:lo=mid
        head=delta*lo;kl=divergence(pred(lo)).item()
        assert torch.isfinite(head).all() and 0<kl<=.006001
        trace=root/(method+'_trace.csv');save(trace,logs)
        return head,dict(arm=method,frames=len(w),steps=64,scale=lo,kl=kl,norm=head.norm().item(),
                         grad=grad,seconds=time.monotonic()-start,trace=sha(trace))


def main():
    assert not torch.cuda.is_available() and sha(source)==index
    test()
    if sys.argv[1:]==['--test']:return
    assert sys.argv[1:]==['--train']
    rows=read(source)[:32]
    b,groups=prepare(rows,4,full_episode)
    assert len(b['w'])==1651 and len(set(b['seed'][b['adv']!=0]))==7
    root.mkdir(exist_ok=True)
    meta=dict(source=index,script=sha(Path(__file__)),loader=sha(Path('horizon/full_groups.py')),check=sha(Path('horizon/expand.py')))
    if (root/'inputs.csv').exists():assert read(root/'inputs.csv')==[meta]
    else:save(root/'inputs.csv',[meta]);save(root/'groups.csv',groups)
    table=root/'updates.csv';done=read(table) if table.exists() else []
    assert [r['arm'] for r in done]==list(arms[:len(done)])
    for r in done:assert sha(Path(r['path']))==r['sha256'] and sha(root/(r['arm']+'_trace.csv'))==r['trace']
    for a in arms[len(done):]:
        p=root/(a+'.pt');assert not p.exists()
        head,row=train(b,a);tmp=p.with_suffix('.part');torch.save(head,tmp);tmp.replace(p)
        row.update(path=str(p),sha256=sha(p));done.append(row);save(table,done);print('trained',row,flush=True)
    print('finished pair_mass',len(done))


if __name__=='__main__':main()
