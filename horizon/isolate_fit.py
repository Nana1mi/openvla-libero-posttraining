"""Ablate successful sub-instruction distillation and failure-only policy loss."""
from pathlib import Path
import sys,os,time
import numpy as np
import torch
from persist_fit import source,provenance as upstream,assign,batch,fixed,old,pool,split,tests,root as parent
from verify import read,save,sha
root=Path('horizon/isolate_fit')
arms=['neg','teach','other']

def provenance(create=False):
    upstream()
    assert sha(parent/'updates.csv')=='f4b99b1c09f9d4084c5e33020dbb4abd3e77f5774bdacf30aa5ab4a77dba397f'
    assert sha(parent/'prefix.csv')=='a9f82b3be4a7ca74a15275db41e35991d3ed27e1f256c8214d4811e09f3c5472'
    paths=[parent/s for s in ('source.csv','prefix.csv','updates.csv')]
    paths+=[root.parent/s for s in ('isolate_fit.py','isolate_protocol.md','isolate_eval.py','start_isolate.sh','after_persist.sh')]
    if create:root.mkdir(exist_ok=True)
    fixed(root/'source.csv',[dict(path=p,sha256=sha(p)) for p in paths],create)

def select(arm,good,kd,pg):
    assert arm in arms
    return torch.where(good[:,None],torch.zeros_like(kd) if arm=='neg' else kd,
                       torch.zeros_like(pg) if arm=='teach' else pg)

def loss_tests():
    y=torch.tensor([True,False,False])
    kd=torch.tensor([[1.],[2.],[3.]])
    pg=torch.tensor([[-2.],[3.],[0.]])
    for name,ans in [('neg',[0.,3.,0.]),('teach',[1.,0.,0.]),('other',[1.,3.,0.])]:
        assert select(name,y,kd,pg).flatten().tolist()==ans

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
            choose=c[:,None,None]==0
            data[i].update(target=np.where(choose,a[sl],b[sl]),other=np.where(choose,b[sl],a[sl]))
            assert np.array_equal(np.where(choose,data[i]['target'],data[i]['other']),a[sl])
            assert np.array_equal(np.where(choose,data[i]['other'],data[i]['target']),b[sl])
            rows.append(dict(task=k,fold=r['deep'],seed=s,rep=j,y=r['y'],adv=adv[i],frames=n,
                first=int(hits[0]) if hits[0]<r['steps'] else -1,second=int(hits[1]) if hits[1]<r['steps'] else -1,
                prefix=int(h.sum()),teacher1=int(((c==0)&(h|bool(r['y']))).sum()),teacher2=int(((c==1)&(h|bool(r['y']))).sum())))
        assert off==len(keys)==int(row['frames'])
    assert len(rows)==128 and sum(r['y'] for r in rows)==58
    fixed(parent/'prefix.csv',rows,False)
    for f in range(2):
        cnt=[sum(r['prefix']>0 for r in rows if r['task']==k and r['fold']==f) for k in range(4)]
        assert min(cnt)>0
        print('fold',f,cnt,'prefix frames',sum(r['prefix'] for r in rows if r['fold']==f))
    print('prefix',sha(parent/'prefix.csv'))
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
        term=select(arm,good,kd,pg)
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
        assert len(ix)==64 and (b['adv']<0).any() and (b['adv']>0).any()
        key='other' if arm=='other' else 'target'
        t=torch.as_tensor(np.concatenate([data[i][key] for i in ix])).float().log_softmax(-1)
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
    tests();loss_tests();create=args==['--prepare'];provenance(create)
    spec,data=prepare(create)
    if not create:fit(spec,data)
