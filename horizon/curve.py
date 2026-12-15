from pathlib import Path
import time
import numpy as np
import torch
from verify import sha,save,read as records

root=Path('horizon/curve')
previous=Path('pcsd/segment')
manifest='3e5ff9737c313faa54e5069a49bb6ca846868d637bd9a01f5e7244abc42d66f8'

def select():
    assert sha(previous/'manifest.csv')==manifest
    hashes={r['file']:r['sha256'] for r in records(previous/'manifest.csv')}
    rng=np.random.default_rng(593712)
    groups=[[91200,91201,91202,91205],[91303,91305,91306,91307]]
    for g in groups:rng.shuffle(g)
    order=np.array(groups).T.flatten();seq=[];rows=[]
    for i,seed in enumerate(order):
        path=previous/'raw'/f't{seed}.npz';assert sha(path)==hashes[str(path)]
        with np.load(path) as x:
            assert int(x['task'])==i%2 and int(x['seed'])==seed
            reps=np.unique(x['rep'][x['y']==1]);j=int(rng.choice(reps));ix=x['rep']==j
            assert (x['y'][ix]==1).all() and (x['step'][ix]==np.arange(ix.sum())*4).all()
            assert (x['pre'][ix][0,-2:].sum()==1 and x['pre'][ix][0,-2:].argmin()==x['target'])
            d={k:x[k][ix] for k in ('h','ids','z','pos')}
            assert d['ids'].min()>=31744 and d['ids'].max()<32000
            d['w']=np.ones(ix.sum())/ix.sum();seq.append(d)
            rows.append(dict(order=i+1,seed=seed,task=i%2,rep=j,frames=ix.sum(),success_pool=len(reps),phase=int(x['phase']),sha256=hashes[str(path)]))
    save(root/'selection.csv',rows);return seq

def train(b,mode,arm):
    t=time.monotonic();h=b['h'];w=b['w'];z=b['z'];target=b['pos'].log_softmax(-1).detach();old=z.log_softmax(-1).detach()
    assert abs(w.sum().item()-1.)<1e-5 and not target.requires_grad
    idx={'self':old.argmax(-1),'teacher':target.argmax(-1),'sft':b['ids'].long()-31744}
    delta=torch.zeros((256,4096),device=h.device,requires_grad=True)
    opt=torch.optim.Adam([delta],lr=1e-5)
    def avg(x):return (w*x.mean(1)).sum()
    def kl(p,q):return avg((p.exp()*(p-q)).sum(-1))
    def pred(s):return (z+h@(delta.T*s)).log_softmax(-1)
    logs=[]
    for step in range(65):
        cur=pred(1.);trust=kl(old,cur)
        if mode=='rev':loss=kl(cur,target)
        elif mode=='fwd':loss=kl(target,cur)
        else:loss=-avg(cur.gather(-1,idx[mode][...,None]).squeeze(-1))
        total=loss+.1*trust;assert torch.isfinite(total)
        logs.append(dict(step=step,loss=loss.item(),kl=trust.item(),norm=delta.norm().item()))
        if step==64:break
        opt.zero_grad();total.backward();opt.step()
    with torch.no_grad():
        lo,hi=0.,1.
        if kl(old,pred(hi))<=.006:lo=hi
        else:
            for _ in range(19):
                mid=(lo+hi)/2
                if kl(old,pred(mid))>.006:hi=mid
                else:lo=mid
        out=delta*lo;actual=kl(old,pred(lo)).item()
        assert 0<actual<=.006001 and torch.isfinite(out).all()
        save(root/f'{arm}_trace.csv',logs)
        metrics=dict(arm=arm,frames=len(h),teacher_frames=len(h) if mode in ('rev','fwd','teacher') else 0,updates=64,scale=lo,kl=actual,norm=out.norm().item(),seconds=time.monotonic()-t)
        print('trained',metrics);return out.cpu(),metrics

def main(check=False):
    ck=root/'ck';ck.mkdir(parents=True,exist_ok=True);seq=select()
    names=['base'];weights=[torch.zeros(256,4096)];meta=[];updates=[]
    for n,mode in [(n,m) for n in (1,4,8) for m in ('sft','rev','fwd')]+[(4,'teacher'),(4,'self')]:
        arm=mode+str(n);names.append(arm);path=ck/f'{arm}.pt'
        batch={k:torch.as_tensor(np.concatenate([d[k] for d in seq[:n]]),device='cpu' if check else 'cuda',dtype=torch.float32) for k in seq[0] if k!='pos' or mode not in ('self','sft')}
        batch['w']/=n
        if 'pos' not in batch:batch['pos']=batch['z']
        out,row=train(batch,mode,arm);updates.append(row)
        if check:continue
        if path.exists():torch.testing.assert_close(out,torch.load(path,weights_only=True),rtol=0,atol=0)
        else:
            torch.save(out,path.with_suffix('.part'));path.with_suffix('.part').replace(path)
        weights.append(out);meta.append(dict(arm=arm,path=str(path),sha256=sha(path)))
    if check:return
    from rep import run_panel
    manifest_path=root/'weights.csv'
    if manifest_path.exists():assert records(manifest_path)==meta
    else:assert not (root/'episodes.csv').exists()
    save(root/'weights.csv',meta);save(root/'updates.csv',updates)
    run_panel(root,names,torch.stack(weights).cuda(),[(k,list(range(95100+100*k,95104+100*k))) for k in range(3)],2)

if __name__=='__main__':
    import sys
    check='--cpu-test' in sys.argv
    if check:root=Path('horizon/check')
    main(check)
