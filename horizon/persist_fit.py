"""Persistent partial achievements in failed trajectories. Offline CPU training."""
from pathlib import Path
import sys,os,time
import numpy as np
import torch
from retest_fit import source, provenance as upstream, assign, batch, fixed, root as old, pool
from verify import read,save,sha
root=Path('horizon/persist_fit')
arms=['persist','route','mask']

def provenance(create=False):
    upstream()
    assert sha(old/'updates.csv')=='36daec685d2ed1daf3ce5fee167f181b23d4442523166f911fc3b75711cc2c3a'
    paths=[old/s for s in ('source.csv','updates.csv','prompts.csv','cache.csv','frames.csv')]
    paths+=[root.parent/s for s in ('persist_fit.py','persist_protocol.md','persist_eval.py','start_persist.sh','after_retest.sh')]
    if create:root.mkdir(exist_ok=True)
    fixed(root/'source.csv',[dict(path=p,sha256=sha(p)) for p in paths],create)

def split(k,pre,post,idx,adv):
    cols=[1,0] if k==0 else [0,1]
    pre,post=pre[:,cols],post[:,cols]
    n=len(post)
    hits=n-np.cumprod(post[::-1].astype(int),axis=0).sum(0)
    hits[(hits==0)&(pre[0]==1)]=n
    pending=np.where(hits>=idx[:,None],hits,n)
    choose=pending.argmin(1)
    hit=np.zeros(len(idx),bool)
    if post[-1].all():
        assert adv>=0 and (pending.min(1)<n).all()
    elif adv<0:
        j=int(hits.argmin())
        if hits[j]<n and (k>=2 or j==0):
            hit=idx<=hits[j];choose[hit]=j
    return hits,choose,hit

def tests():
    def case(k,rows,a=-1,init=(0,0)):
        rows=np.array(rows)
        return split(k,np.array([init]+rows[:-1].tolist()),rows,np.arange(len(rows)),a)
    assert not case(0,[[1,0]])[2].any()
    assert not case(1,[[1,0],[0,0]])[2].any()
    assert not case(2,[[0,1]],init=(0,1))[2].any()
    assert not case(1,[[1,0]],0)[2].any()
    assert case(0,[[0,1],[0,1]])[2].tolist()==[True,False]
    assert case(3,[[0,1],[0,0],[0,1],[0,1]])[2].tolist()==[True,True,True,False]
    assert case(2,[[0,1],[1,1]],1)[1].tolist()==[1,0]
    assert case(1,[[1,0],[1,1]],0)[1].tolist()==[0,1]
    assert case(0,[[1,1]],1)[1].tolist()==[0]

def prepare(create):
    _,spec,data=source('new')
    adv={i:a for f in range(2) for i,a in assign(spec,'d4',f)[1].items()}
    rows=[];cache=read(old/'cache.csv');assert len(cache)==4
    for k,row in enumerate(cache):
        p=old/f'task{k}.npz';assert int(row['task'])==k and sha(p)==row['sha256']
        with np.load(p,allow_pickle=False) as x:
            a,b,keys,ids=[x[t] for t in ('first','second','key','ids')]
        assert a.shape==b.shape==(len(keys),7,256) and np.isfinite(a).all() and np.isfinite(b).all()
        off=0
        for i,r in enumerate(spec):
            if r['task']!=k:continue
            s,j,n=r['seed'],r['rep'],r['frames'];sl=slice(off,off+n);off+=n
            with np.load(pool/'raw'/f'{s}_{j}.npz',allow_pickle=False) as x:
                idx=x['idx'];hits,c,h=split(k,x['pre'],x['post'],idx,adv[i])
            np.testing.assert_array_equal(keys[sl],[(s,j,t) for t in idx])
            np.testing.assert_array_equal(ids[sl],data[i]['ids'])
            data[i].update(hit=h,target=np.where(c[:,None,None]==0,a[sl],b[sl]))
            rows.append(dict(task=k,fold=r['deep'],seed=s,rep=j,y=r['y'],adv=adv[i],frames=n,
                first=int(hits[0]) if hits[0]<r['steps'] else -1,second=int(hits[1]) if hits[1]<r['steps'] else -1,
                prefix=int(h.sum()),teacher1=int(((c==0)&(h|bool(r['y']))).sum()),teacher2=int(((c==1)&(h|bool(r['y']))).sum())))
        assert off==len(keys)==int(row['frames'])
    assert len(rows)==128 and sum(r['y'] for r in rows)==58
    fixed(root/'prefix.csv',rows,create)
    for f in range(2):
        cnt=[sum(r['prefix']>0 for r in rows if r['task']==k and r['fold']==f) for k in range(4)]
        assert min(cnt)>0
        print('fold',f,cnt,'prefix frames',sum(r['prefix'] for r in rows if r['fold']==f))
    print('prefix',sha(root/'prefix.csv'))
    return spec,data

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
        ratio=(pick(cur)-pick(old)).exp()
        pg=-torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv)
        kd=(cur.exp()*(cur-targets)).sum(-1)
        term=torch.where(good[:,None],kd,pg)
        if arm=='persist':term=torch.where(batch['hit'][:,None],kd,term)
        elif arm=='mask':term=torch.where(batch['hit'][:,None],torch.zeros_like(term),term)
        else:assert arm=='route'
        loss=avg(term)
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

def fit(spec,data):
    jobs=[(arm,f) for arm in arms for f in range(2)]
    path=root/'updates.csv';done=read(path) if path.exists() else []
    assert [r['name'] for r in done]==[f'{a}_{f}' for a,f in jobs[:len(done)]]
    for j,(arm,f) in enumerate(jobs):
        name=f'{arm}_{f}';folder=root/name;folder.mkdir(exist_ok=True)
        method=arm
        ck=folder/'delta.pt';trace=folder/(method+'_trace.csv')
        if j<len(done):
            assert sha(ck)==done[j]['sha256'] and sha(trace)==done[j]['trace'];continue
        assert not ck.exists() and not trace.exists()
        ix,adv,_=assign(spec,'d4',f);b=batch(spec,data,ix,adv)
        b['hit']=torch.as_tensor(np.concatenate([data[i]['hit'] for i in ix]))
        assert len(ix)==64 and b['hit'].any() and (b['adv'][b['hit']]<0).all()
        t=torch.as_tensor(np.concatenate([data[i]['target'] for i in ix])).float().log_softmax(-1)
        assert t.shape==b['z'].shape and t.isfinite().all()
        head,stats=train(b,t,method,folder)
        with torch.no_grad():
            p=b['z'].double().log_softmax(-1)
            q=(b['z'].double()+b['h'].double()@head.double().T).log_softmax(-1)
            actual=float(((p.exp()*(p-q)).sum(-1).mean(1)*b['w'].double()).sum())
            assert 0<actual<=.006001 and abs(actual-stats['kl'])<1e-6
        tmp=ck.with_suffix('.part');torch.save(head,tmp);tmp.replace(ck)
        done.append(dict(name=name,**stats,verified_kl=actual,path=str(ck),sha256=sha(ck),trace=sha(trace)))
        save(path,done);print('verified fit',name,actual,flush=True)
        del b,p,q
    assert len(done)==6
    print('verified fits',len(done),sha(path))


if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1' and torch.get_num_threads()<=2
    args=sys.argv[1:];assert args in (['--prepare'],['--fit'])
    tests();create=args==['--prepare'];provenance(create)
    spec,data=prepare(create)
    if not create:fit(spec,data)
