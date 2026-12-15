"""Train heads for the order-ambiguous manipulation experiment."""
from pathlib import Path
import time
import numpy as np
import torch
from packet import mix
from verify import read,save,sha

arms=['base','sft','grpo','first','second','token','packet','hard_prefix']
root=Path('horizon/branch')

@torch.no_grad()
def teachers(batch):
    a,b=batch['first'],batch['second'];ids=batch['ids'].long()-31744
    token,packet,post=mix(a,b,ids)
    left=a.log_softmax(-1);right=b.log_softmax(-1)
    # Hard expert selection is also causal. For ties use the equal conditionals mixture.
    hard=torch.where((post[...,0]>post[...,1])[...,None],left,right)
    hard=torch.where((post[...,0]==post[...,1])[...,None],token,hard)
    targets=dict(first=left,second=right,token=token,packet=packet,hard_prefix=hard)
    for q in targets.values():
        assert not q.requires_grad and torch.isfinite(q).all()
        assert (q.exp().sum(-1)-1).abs().max()<1e-5
    return targets

def train(batch,targets,arm,folder,steps=64):
    start=time.monotonic();h=batch['h'];z=batch['z'];w=batch['w'];old=z.log_softmax(-1).detach()
    ids=(batch['ids'].long()-31744)[...,None];good=batch['y'].bool();adv=batch['adv'][:,None]
    assert abs(w.sum().item()-1)<1e-5 and abs((w*adv[:,0]).sum().item())<1e-5
    assert good.any() and (~good).any() and adv.abs().max()>0
    delta=torch.zeros((256,4096),device=h.device,requires_grad=True)
    opt=torch.optim.Adam([delta],lr=1e-5);rows=[]
    def pred(scale):return (z+h@(delta.T*scale)).log_softmax(-1)
    def avg(v):return (v.mean(1)*w).sum()
    def kl(p,q):return avg((p.exp()*(p-q)).sum(-1))
    def pick(log):return log.gather(-1,ids).squeeze(-1)
    for i in range(steps+1):
        cur=pred(1.);trust=kl(old,cur)
        if arm=='sft':loss=-avg(pick(cur)*good[:,None])/w[good].sum()
        elif arm=='grpo':
            ratio=(pick(cur)-pick(old)).exp()
            loss=-avg(torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv))
        else:loss=kl(cur,targets[arm])
        objective=loss+.1*trust;assert torch.isfinite(objective)
        rows.append(dict(arm=arm,step=i,loss=loss.item(),trust=trust.item(),norm=delta.norm().item()))
        if i==steps:break
        opt.zero_grad();objective.backward();opt.step()
    with torch.no_grad():
        lo,hi=0.,1.
        if kl(old,pred(hi)).item()<=.006:lo=1.
        else:
            for _ in range(19):
                mid=(lo+hi)/2
                if kl(old,pred(mid)).item()>.006:hi=mid
                else:lo=mid
        head=delta*lo;final=pred(lo);actual=kl(old,final).item()
        assert torch.isfinite(head).all() and 0<actual<=.006001
        save(folder/f'{arm}_trace.csv',rows)
        row=dict(arm=arm,frames=len(w),steps=steps,kl=actual,norm=head.norm().item(),scale=lo,
                 tv=avg(.5*(old.exp()-final.exp()).abs().sum(-1)).item(),seconds=time.monotonic()-start)
        print('trained',row,flush=True);return head.cpu(),row

def regress():
    from coverage_probe import sets
    folder=Path('horizon/packet/regression');folder.mkdir(parents=True,exist_ok=True)
    _,prev,manifest=sets[0];assert sha(prev/'manifest.csv')==manifest
    hashes={r['file']:r['sha256'] for r in read(prev/'manifest.csv')};parts=[]
    for f in sorted((prev/'raw').glob('t*.npz')):
        assert sha(f)==hashes[str(f)]
        with np.load(f) as x:
            rep=x['rep'];y=x['y'][x['step']==0].astype(float);assert len(y)==6
            parts.append(dict(h=x['h'],z=x['z'],ids=x['ids'],y=x['y'],first=x['pos'],second=x['neg'],
                              adv=((y-y.mean())/(y.std()+1e-8))[rep],w=1./np.bincount(rep)[rep]/48))
    batch={k:torch.as_tensor(np.concatenate([p[k] for p in parts]),dtype=torch.float32) for k in parts[0]}
    assert len(batch['w'])==960 and len(parts)==8
    targets=teachers(batch);metrics=[];heads={}
    for arm in ['sft','grpo','first','packet','token','hard_prefix','second']:
        head,row=train(batch,targets,arm,folder);heads[arm]=head
        path=folder/f'{arm}.pt';torch.save(head,path);row['sha256']=sha(path);row['replay_relative_l2']=''
        if arm in ('sft','grpo','first'):
            ref=prev/'ck'/('opsd.pt' if arm=='first' else arm+'.pt');assert sha(ref)==hashes[str(ref)]
            original=torch.load(ref,map_location='cpu',weights_only=True)
            err=float((head-original).norm()/original.norm());print('reference',arm,err,flush=True)
            row['replay_relative_l2']=err;assert err<.002
        metrics.append(row);save(folder/'updates.csv',metrics)
    for a in ('token','hard_prefix','first','second'):
        print('packet difference',a,float((heads['packet']-heads[a]).norm()))
    print('regression passed. Legacy incompatible prompts are NOT evidence of two valid goals.')

if __name__=='__main__':regress()
