from pathlib import Path
import numpy as np, torch,csv,time,sys
root=Path('pcsd');raw=root/'raw';ck=root/'ck'
segment='segment' in sys.argv
if segment:
    root=root/'segment';raw=root/'raw';ck=root/'ck'
arms=['grpo','sft','opsd','rlcsd','road','route','dual','joint','pcsd']
def write(name,rows):
    with (root/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def lp(z):
    z=z.astype(float);z-=z.max(-1,keepdims=True);return z-np.log(np.exp(z).sum(-1,keepdims=True))
def sign_agree(s,y):
    d=np.subtract.outer(s,s);r=np.subtract.outer(y,y);ix=np.triu(abs(r)>1e-8,1)
    if segment:d[abs(d)<1e-6]=0
    return float(np.sign(d[ix]*r[ix]).mean()) if ix.any() else 0.
def prepare(files):
    values=[];data=[];rows=[];cal=[]
    for group,file in enumerate(files):
        x=dict(np.load(file));seed=int(x['seed']);task=int(x['task']);phase=int(x['phase']);target=int(x['target']);m=x['step']==0
        y=x['y'][m].astype(float);assert len(y)==6;out=y.reshape(3,2);q=out.mean(1);adv=(y-y.mean())/(y.std()+1e-8);np.testing.assert_array_equal(x['ids'][m][::2],x['ids'][m][1::2])
        assert abs(adv.sum())<1e-6 and np.array_equal(x['rep'][m],np.arange(6))
        assert x['ids'].min()>=31744 and x['ids'].max()<32000
        span=16 if segment else 1
        idx=np.flatnonzero(x['step']<span).reshape(6,-1)
        np.testing.assert_array_equal(x['ids'][idx[::2]],x['ids'][idx[1::2]])
        idx=idx[::2];keyids=x['ids'][idx]
        unique=np.unique(keyids,axis=0,return_inverse=True)[1].reshape(-1)
        chosen=lambda key:np.take_along_axis(lp(x[key][idx]),(keyids-31744)[...,None],-1)[...,0].sum(1)
        pos,neg,base=map(chosen,['pos','neg','z']);d=pos-neg;ix=3+target*3;post=x['post'][idx[:,-1]];pre=x['pre'][m][::2]
        distance=np.linalg.norm(post[:,:3]-post[:,ix:ix+3],axis=1);lift=post[:,ix+2]-pre[:,ix+2];physical=100*lift-10*distance
        scores=dict(pos=pos.sum(1),neg=neg.sum(1),contrast=d.sum(1),base=base.sum(1),physical=physical,xyz=d[:,:3].sum(1),rot=d[:,3:6].sum(1),grip=d[:,6])
        for j in range(3):
            values.append(dict(seed=seed,task=task,phase=phase,candidate=j,action_group=unique[j],contact=x['contact'][m][0,target],distance=distance[j],lift=lift[j],y0=int(out[j,0]),y1=int(out[j,1]),q=q[j],**{key:v[j] for key,v in scores.items()}))
        a={key:sign_agree(s,q) for key,s in scores.items()};cal.append(dict(seed=seed,task=task,phase=phase,pairs=int(np.triu(q[:,None]!=q,1).sum()),**a))
        r=x['rep'];weights=1/np.bincount(r)[r]/6/len(files)
        for j in range(6):rows.append(dict(seed=seed,rep=j,success=y[j],adv=adv[j],steps=int(np.sum(r==j))))
        data.append({**{k:x[k] for k in ['h','z','ids','pos','neg','y','step']},'adv':adv[r],'w':weights,'traj':group*6+r})
    write('values.csv',values);write('groups.csv',rows);write('calibration.csv',cal)
    gates=[]
    for g,row in enumerate(cal):
        others=[a for a in cal if a['seed']!=row['seed'] and a['phase']==row['phase'] and a['pairs']]
        weight=[max(0.,sum(a[k] for a in others)/(len(others)+2)) for k in ['xyz','rot','grip']]
        gates.append(dict(seed=row['seed'],others=len(others),xyz=weight[0],rot=weight[1],grip=weight[2]))
        data[g]['gate']=(data[g]['step'][:,None]<16)*np.repeat(weight,[3,3,1])[None,:]
    write('gates.csv',gates);print('gates',gates)
    return {k:torch.as_tensor(np.concatenate([x[k] for x in data]),device='cuda',dtype=torch.float32) for k in data[0]}

def train(b):
    old=b['z'].log_softmax(-1).detach();pos=b['pos'].log_softmax(-1).detach();neg=b['neg'].log_softmax(-1).detach();h=b['h'];w=b['w'];ids=(b['ids'].long()-31744)[...,None];ok=b['y'].bool();A=b['adv'][:,None];adv=A.clamp(-2,2);assert abs(w.sum().item()-1)<1e-5
    def pick(z):return z.gather(-1,ids).squeeze(-1)
    def avg(z):return (w*z.mean(1)).sum()
    def kld(p,q):return (p.exp()*(p-q)).sum(-1)
    ntraj=int(b['traj'].max())+1
    def reduce(z):return torch.zeros(ntraj,device='cuda').scatter_add_(0,b['traj'].long(),z.sum(1))
    from safetensors import safe_open
    with safe_open('native/model/model-00004-of-00004.safetensors',framework='pt') as f:
        head=f.get_tensor('language_model.lm_head.weight').cuda().bfloat16()
    recon=torch.empty_like(b['z'])
    # Replay the original GEMM shapes: two layouts, still-live replicas, one token at a time.
    for group in range(ntraj//12):
        for t in b['step'].unique():
            ix=((b['traj']//12==group)&(b['step']==t)).nonzero().flatten()
            if not len(ix):continue
            for j in range(7):recon[ix,j]=(h[ix,j].bfloat16()@head.T)[:,31744:32000].float()
    err=avg(kld(old,recon.log_softmax(-1))).item()
    print('reprojection',err,'max logit error',(recon-b['z']).abs().max().item())
    assert abs(err)<1e-4 and not any(v.requires_grad for v in (old,pos,neg))
    contrast=pos-neg;cr=pick(contrast);mod=A+.5*torch.tanh(cr);mod=torch.where(A>0,mod.clamp_min(0),torch.where(A<0,mod.clamp_max(0),0.))
    mask=(cr.abs()>.5).float();prox=old.scatter_add(-1,ids,adv[:,:,None].expand_as(ids));shift=.25*contrast.clamp(-2,2);gate=b['gate'][...,None]
    teachers={k:v.log_softmax(-1).detach() for k,v in dict(road=prox,dual=pos+shift,joint=prox+shift*(b['step']<16)[:,None,None],pcsd=prox+shift*gate).items()}
    assert all(not v.requires_grad and torch.isfinite(v).all() for v in teachers.values())
    print('batch',len(h),'tokens',h.shape[0]*7,'positive',float(w[ok].sum()),'PCSD vs ROAD KL',float(avg(kld(teachers['pcsd'],teachers['road']))))
    rows=[];final=[];assert ok.any() and (~ok).any() and A.abs().sum()>0
    for arm in arms:
        start=time.monotonic();delta=torch.zeros((256,4096),device='cuda',requires_grad=True);opt=torch.optim.Adam([delta],lr=1e-5)
        for step in range(65):
            cur=(b['z']+h@delta.T).log_softmax(-1);trust=avg(kld(old,cur));sample=pick(cur);ratio=(sample-pick(old)).exp()
            def pg(adv):return -torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv)
            if arm=='grpo':loss=avg(pg(A))
            elif arm=='sft':loss=avg(-sample*ok[:,None])/w[ok].sum()
            elif arm=='opsd':loss=avg(kld(cur,pos))
            elif arm=='route':loss=avg(torch.where(ok[:,None],kld(cur,pos),pg(A)))
            elif arm=='rlcsd':
                loss=(reduce(pg(A)*(1-mask))/reduce(1-mask).clamp_min(1)+reduce(pg(mod)*mask)/reduce(mask).clamp_min(1)).mean()
            else:loss=avg(kld(teachers[arm],cur))
            obj=loss+.1*trust;assert torch.isfinite(obj)
            rows.append(dict(arm=arm,step=step,task_loss=loss.item(),kl=trust.item(),norm=delta.norm().item(),entropy=avg(-(cur.exp()*cur).sum(-1)).item()))
            if step==64:break
            opt.zero_grad();obj.backward();opt.step()
        with torch.no_grad():
            def at(scale):return avg(kld(old,(b['z']+h@(scale*delta.T)).log_softmax(-1))).item()
            left=0.;right=1.
            if at(1.)>.006:
                for _ in range(19):
                    mid=(left+right)/2
                    if at(mid)>.006:right=mid
                    else:left=mid
            else:left=1.
            output=left*delta.detach();assert torch.isfinite(output).all() and at(left)<=.006001
            torch.save(output.cpu(),ck/f'{arm}.pt')
            final.append(dict(arm=arm,updates=64,scale=left,kl=at(left),norm=output.norm().item(),seconds=time.monotonic()-start));print('trained',final[-1]);write('train.csv',rows);write('updates.csv',final)

if __name__=='__main__':
    files=sorted(raw.glob('t*.npz'));assert len(files)==8 and torch.cuda.device_count()==1
    assert not list(ck.glob('*.pt'));torch.manual_seed(91721);train(prepare(files))
    p,r=[torch.load(ck/f'{arm}.pt',map_location='cpu',weights_only=True) for arm in ['pcsd','road']]
    print('PCSD ROAD identical',torch.equal(p,r),'difference',(p-r).norm().item())
