"""Matched old-prefix trust for all within-action distillation controls."""
from pathlib import Path
import time
import torch
import numpy as np
from prefix_paths import examples,root,sources
from verify import read,save,sha

arms=['base','sft']+[a+'_'+m for a in sources for m in ('fwd','hard')]

def train(b,arm,folder):
    t=time.monotonic();w=b['w'];i=0 if arm=='sft' else sources.index(arm.split('_')[0])
    target=b['pos'][i].log_softmax(-1).detach();anchor=b['z'][0].log_softmax(-1).detach()
    idx=b['ids'][0].long()-31744 if arm=='sft' else target.argmax(-1)
    assert not target.requires_grad and not anchor.requires_grad and abs(w.sum().item()-1)<1e-6
    delta=torch.zeros((256,4096),device=w.device,requires_grad=True)
    opt=torch.optim.Adam([delta],lr=1e-5);logs=[]
    def pred(j,s):return (b['z'][j]+b['h'][j]@(delta.T*s)).log_softmax(-1)
    def avg(v):return (w*v.mean(1)).sum()
    def kl(p,q):return avg((p.exp()*(p-q)).sum(-1))
    def trust(s):return kl(anchor,pred(0,s))
    for step in range(65):
        cur=pred(i,1.);reg=trust(1.)
        loss=kl(target,cur) if arm.endswith('fwd') else -avg(cur.gather(-1,idx[...,None]).squeeze(-1))
        objective=loss+.1*reg;assert torch.isfinite(objective)
        logs.append(dict(step=step,loss=loss.item(),kl=reg.item(),norm=delta.norm().item()))
        if step==64:break
        opt.zero_grad();objective.backward();opt.step()
    with torch.no_grad():
        lo,hi=0.,1.
        if trust(1.)<=.006:lo=1.
        else:
            for _ in range(19):
                mid=(lo+hi)/2
                if trust(mid)>.006:hi=mid
                else:lo=mid
        out=delta*lo;actual=trust(lo).item()
        assert 0<actual<=.006001 and torch.isfinite(out).all()
        row=dict(arm=arm,frames=len(w),teacher_frames=0 if arm=='sft' else len(w),updates=64,
                 kl=actual,norm=out.norm().item(),scale=lo,seconds=time.monotonic()-t)
        for j,source in enumerate(sources):
            p=b['z'][j].log_softmax(-1);q=b['pos'][j].log_softmax(-1);cur=pred(j,lo)
            row['kl_'+source]=kl(p,cur).item();row['gain_'+source]=(kl(q,p)-kl(q,cur)).item()
        save(folder/f'{arm}_trace.csv',logs);return out.cpu(),row

def prepare(data,device):
    b={k:torch.as_tensor(v,dtype=torch.float32,device=device) for k,v in data.items()}
    assert b['h'].shape==(3,152,7,4096) and b['pos'].shape==b['z'].shape==(3,152,7,256)
    assert b['ids'].shape==(3,152,7) and b['w'].shape==(152,) and b['w'].min()>0
    return b

def fit(data):
    b=prepare(data,'cuda');ck=root/'ck';ck.mkdir(exist_ok=True);rows=[];meta=[];heads=[torch.zeros(256,4096)]
    for arm in arms[1:]:
        head,row=train(b,arm,root);print('trained',row,flush=True);rows.append(row);heads.append(head)
        path=ck/f'{arm}.pt'
        if path.exists():torch.testing.assert_close(head,torch.load(path,map_location='cpu',weights_only=True),rtol=0,atol=0)
        else:
            tmp=path.with_suffix('.part');torch.save(head,tmp);tmp.replace(path)
        meta.append(dict(arm=arm,path=str(path),sha256=sha(path)))
    manifest=root/'weights.csv'
    if manifest.exists():assert read(manifest)==meta
    else:assert not (root/'episodes.csv').exists()
    save(root/'updates.csv',rows);save(manifest,meta)
    return torch.stack(heads)

def regress():
    folder=root/'regression';folder.mkdir(exist_ok=True,parents=True);parts=[]
    for *_,d in examples():
        x={k:np.stack([d[k]]*3) for k in ('ids','z','pos','h')};x['w']=np.full(len(d['ids']),1/(8*len(d['ids'])))
        parts.append(x)
    data={key:np.concatenate([p[key] for p in parts],axis=0 if key=='w' else 1) for key in parts[0]}
    b=prepare(data,'cpu');manifest=Path('horizon/eight/weights.csv')
    assert sha(manifest)=='fe1faa03a53c970a33ee789474451495af07f6f4cf799602f632c168f60c3501'
    refs={r['arm']:r for r in read(manifest)};rows=[]
    for arm in ('sft','logged_fwd','logged_hard'):
        head,row=train(b,arm,folder)
        r=refs[{'sft':'orig_sft','logged_fwd':'orig_fwd','logged_hard':'orig_teacher'}[arm]]
        p=Path(r['path']);assert sha(p)==r['sha256'];ref=torch.load(p,map_location='cpu',weights_only=True)
        row['relative_l2']=float((head-ref).norm()/ref.norm());assert row['relative_l2']<.002,row
        print(arm,row['relative_l2'],row['kl'],row['seconds']);rows.append(row)
    save(folder/'updates.csv',rows)

if __name__=='__main__':regress()
