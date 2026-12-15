import os,sys,hashlib
from pathlib import Path
import numpy as np
from original_pool import sha,read,save,fixed,uuid,bddl,predicates,progress,tasks,cap,commands
home=Path('horizon/online2')
arms=['sft','grpo','sdpo','route','srpo']
fit0=Path('horizon/original_fit')
def parent(arm):
    import torch
    r,=[r for r in read(fit0/'updates.csv') if r['arm']==arm]
    p=Path(r['path']);assert sha(p)==r['sha256']
    st=torch.load(p,map_location='cpu',weights_only=True)
    assert st['step']==10 and st['delta'].shape==(256,4096) and st['ema'].shape==st['delta'].shape
    assert int(next(iter(st['optimizer']['state'].values()))['step'])==10
    return st
def fp32(z,ids,u,stats):
    assert z.dtype==np.float32 and np.isfinite(z).all()
    d=z.astype(float);d-=d.max(-1,keepdims=True)
    p=np.exp(d);p/=p.sum(-1,keepdims=True)
    take=lambda a:np.take_along_axis(a,(ids-31744)[...,None],axis=-1)[...,0]
    high=take(p.cumsum(-1));low=high-take(p)
    un=u.astype(np.float32).astype(float)
    gap=np.maximum(low-un,un-high)
    assert gap.max()<2e-6
    err=np.abs(np.log(take(p))-stats[...,3]).max()
    entropy=np.abs(-(p*np.log(p)).sum(-1)-stats[...,1]).max()
    assert err<1e-5 and entropy<1e-5
    return dict(tokens=ids.size,gap=max(0.,float(gap.max())),boundary=int((gap>=0).sum()),grip_boundary=int((gap[:,6]>=0).sum()),lp_err=err,h_err=entropy)
def manifest():
    home.mkdir(exist_ok=True)
    train=[dict(task=k,seed=131100+100*k,rep=i,noise=(131100+100*k)*100+i) for k in range(4) for i in range(8)]
    held=[dict(task=k,seed=132100+k*100+j,noise=(132100+k*100+j)*100+91) for k in range(4) for j in range(8)]
    used={r['seed'] for p in home.parent.glob('*/episodes.csv') for r in read(p) if 'seed' in r}
    assert not used & {str(t['seed']) for t in train+held}
    fixed(home/'train.csv',train);fixed(home/'hold.csv',held)
    for r in read(Path('horizon/original_pool/source.csv')):assert sha(Path(r['path']))==r['sha256']
    files=[Path('horizon')/f for f in ('online2_protocol.md','online2_common.py','online2_native.py','online2_pool.py','online2_start.sh','online2_queue.sh','original_pool.py','original_protocol.md','original_fit/updates.csv','original_eval/episodes.csv','original_precision/verified.csv','original_pool/source.csv','online2/train.csv','online2/hold.csv')]
    fixed(home/'source.csv',[dict(path=str(p),sha256=sha(p)) for p in files])
    for a in arms:parent(a)
    print('verified fixed inputs',sha(home/'source.csv'),flush=True)
