"""Training-only matched redistribution control for the ordinal pair comparison."""
from pathlib import Path
import time
import numpy as np
import torch
from pair_mass import root,source,index,mass,partners,prepare,full_episode
from verify import read,save,sha


def main():
    assert not torch.cuda.is_available() and sha(source)==index
    assert sha(root/'summary.csv')=='892164fdc06b79f7a54c6ccc36a60858bcda1c59f6ca2536e439ce008c5d014c'
    assert sha(Path('horizon/pair_mass.py'))==read(root/'inputs.csv')[0]['script']
    path=root/'matched.pt';assert not path.exists() and not (root/'matched.csv').exists()
    stats={r['arm']:r for r in read(root/'summary.csv')}
    alpha=float(stats['adjacent']['redistributed'])/float(stats['rank']['redistributed'])
    assert 0<alpha<1
    b,_=prepare(read(source)[:32],4,full_episode)
    idx=b['ids'].astype(int)-31744;ids=torch.from_numpy(idx)
    z,h,w,adv=[torch.as_tensor(b[k],dtype=torch.float32) for k in ('z','h','w','adv')]
    other=torch.from_numpy(partners(b['z'].astype('d'),idx,'rank'))
    old=z.log_softmax(-1);den=mass(old,ids,other)
    delta=torch.zeros((256,4096),requires_grad=True)
    opt=torch.optim.Adam([delta],lr=1e-5)
    def divergence(q):return (w*(old.exp()*(old-q)).sum(-1).mean(1)).sum()
    def pred(s):return (z+h@(s*delta.T)).log_softmax(-1)
    logs=[];start=time.monotonic()
    for step in range(65):
        q=pred(1.);kl=divergence(q)
        raw=(q-old).gather(-1,ids[...,None]).squeeze(-1).exp()
        rank=(mass(q,ids,other)-den).exp().mean(-1)
        ratio=raw+alpha*(rank-raw)
        loss=-(w*torch.minimum(ratio*adv[:,None],ratio.clamp(.8,1.2)*adv[:,None]).mean(1)).sum()
        obj=loss+.1*kl;assert torch.isfinite(obj)
        logs.append(dict(step=step,loss=loss.item(),kl=kl.item(),norm=delta.detach().norm().item()))
        if step==64:break
        opt.zero_grad();obj.backward()
        if step==0:
            a,b0,c=[float(stats[k][v]) for k,v in [('grpo','grad'),('rank','grad'),('rank','cos_grpo')]]
            expected=np.sqrt(((1-alpha)*a)**2+(alpha*b0)**2+2*alpha*(1-alpha)*a*b0*c)
            norm=float(delta.grad.double().norm());assert abs(norm-expected)<1e-6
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
        seconds=time.monotonic()-start
        trace=root/'matched_trace.csv';save(trace,logs)
        tmp=path.with_suffix('.part');torch.save(head,tmp);tmp.replace(path)
        head=torch.load(path,map_location='cpu',weights_only=True).double()
        full=0.
        for i in range(32):
            ix=b['traj']==i;lp=z[ix].double().log_softmax(-1)
            new=(lp+h[ix].double()@head.T).log_softmax(-1)
            full+=float((lp.exp()*(lp-new)).sum(-1).mean())/32
        assert abs(full-kl)<1e-6 and 0<full<=.006001
        row=dict(arm='matched',path=str(path),sha256=sha(path),source=index,code=sha(Path(__file__)),trace=sha(trace),
                 scale=lo,kl=kl,verified_kl=full,norm=float(head.norm()),grad=norm,predicted_grad=expected,
                 frames=len(w),steps=64,seconds=seconds,alpha=alpha)
        save(root/'matched.csv',[row]);print('verified matched',row)


if __name__=='__main__':main()
