"""Exploratory success replay on two historical full paths, held layouts kept separate."""
from pathlib import Path
import time
import numpy as np
import torch
from prefix_paths import examples
from path_support import histories
from verify import save,read,sha

root=Path('horizon/prefix_guard')
arms=('kl','whole','prefix','shuffled')
fit={(83200,0),(83202,0)}

def source():
    groups=[d for *_,d in examples()]
    w=np.concatenate([np.full(len(d['ids']),1/(8*len(d['ids']))) for d in groups])
    h,z,t=[torch.tensor(np.concatenate([d[k] for d in groups]),dtype=torch.float32) for k in ('h','z','pos')]
    assert h.shape==(152,7,4096) and len(groups)==8 and abs(w.sum()-1)<1e-8
    return h,z.log_softmax(-1),t.log_softmax(-1),torch.tensor(w,dtype=torch.float32)

def replay():
    paths=[]
    for s,i,h,p,ids,stop,hit,y in histories():
        if (s,i) not in fit:continue
        assert hit and y and not p.requires_grad
        perm=torch.tensor(np.random.default_rng(16175+s).permutation(len(p)))
        paths.append((h,p.float(),ids,perm))
    assert [len(a[0]) for a in paths]==[297,315]
    return paths

def penalty(logratios,k,perm,mode):
    if mode=='kl':return k.sum()
    if mode=='whole':return (-logratios.sum()).relu()
    if mode=='shuffled':logratios=logratios[perm]
    else:assert mode=='prefix'
    return (-logratios.cumsum(0)).max().relu()

def checks():
    perm=torch.tensor([2,0,1]);x=torch.tensor([-2.,1.,3.],requires_grad=True)
    assert penalty(x,None,perm,'whole')==0 and penalty(x,None,perm,'shuffled')==0
    val=penalty(x,None,perm,'prefix');assert val==2
    val.backward();torch.testing.assert_close(x.grad,torch.tensor([-1.,0.,0.]))
    for a in arms[1:]:
        z=torch.zeros(3,requires_grad=True);penalty(z,None,perm,a).backward();assert not z.grad.any()
    print('passed terminal cancellation, causal prefix gradient, reordered control, zero initial gradients')

def train(data,paths,mode):
    start=time.monotonic();h,p,t,w=data;assert mode in arms
    head=torch.zeros((256,4096),requires_grad=True);opt=torch.optim.Adam([head],lr=1e-5)
    def kl(a,b):return (a.exp()*(a-b)).sum(-1)
    def avg(k):return (w*k.mean(1)).sum()
    def pred(a,b,scale):return (b+a@(head.T*scale)).log_softmax(-1)
    def trust(scale):return avg(kl(p,pred(h,p,scale)))
    logs=[]
    for j in range(65):
        q=pred(h,p,1.);task=avg(kl(t,q));reg=avg(kl(p,q));guard=[]
        for a,b,ids,perm in paths:
            anchor=b.log_softmax(-1);out=pred(a,b,1.);lr=(out-anchor).gather(-1,ids[...,None]).squeeze(-1).sum(1)
            guard.append(penalty(lr,kl(anchor,out),perm,mode))
            if j==0:assert guard[-1].item()==0 and not lr.any()
        replay_cost=torch.stack(guard).mean();objective=task+.1*reg+.1*replay_cost
        assert torch.isfinite(objective)
        logs.append(dict(step=j,task=task.item(),reg=reg.item(),replay=replay_cost.item(),norm=head.norm().item()))
        if j%16==0:print(mode,j,logs[-1],flush=True)
        if j==64:break
        opt.zero_grad();objective.backward();opt.step()
    with torch.no_grad():
        lo,hi=0.,1.
        if trust(hi)<=.006:lo=hi
        else:
            for _ in range(19):
                mid=(lo+hi)/2
                if trust(mid)>.006:hi=mid
                else:lo=mid
        out=head*lo;actual=trust(lo).item();assert 0<actual<=.006001 and torch.isfinite(out).all()
        gain=avg(kl(t,p)-kl(t,pred(h,p,lo))).item();assert gain>0
        save(root/f'{mode}_trace.csv',logs)
        return out,dict(arm=mode,frames=len(w),extra_frames=sum(len(x[0]) for x in paths),updates=64,
                         train_kl=actual,teacher_gain=gain,norm=out.norm().item(),scale=lo,seconds=time.monotonic()-start)

def main():
    assert not torch.cuda.is_available();checks();ck=root/'ck';ck.mkdir(parents=True,exist_ok=True)
    path=root/'updates.csv';rows=read(path) if path.exists() else []
    assert [r['arm'] for r in rows]==list(arms[:len(rows)])
    files=[Path(__file__),Path('horizon/path_support.py'),Path('horizon/prefix_paths.py')]
    for r in rows:
        assert sha(Path(r['path']))==r['sha256'] and all(sha(f)==r[f.stem] for f in files)
    data=source();paths=replay()
    for arm in arms[len(rows):]:
        dst=ck/(arm+'.pt');assert not dst.exists();head,row=train(data,paths,arm)
        tmp=dst.with_suffix('.part');torch.save(head,tmp);tmp.replace(dst)
        rows.append(dict(**row,path=str(dst),sha256=sha(dst),**{f.stem:sha(f) for f in files}));save(path,rows)
        print('trained',row,flush=True)

if __name__=='__main__':main()
