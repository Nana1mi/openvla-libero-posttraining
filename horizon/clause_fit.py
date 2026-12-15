"""Matched-prefix sub-instruction disagreement. Frozen queries and separate CPU updates."""
from pathlib import Path
import sys,os,time
import numpy as np
import torch
from breadth_train import assign,batch
from breadth import design
from expand import check
from branch_train import train
from expand import tasks
from verify import read,save,sha
root=Path('horizon/clause_fit')
ref=Path('horizon/breadth_heads/new')
pool=Path('horizon/breadth')
arms=['js','shift','entropy']
uuid='GPU-REPLACE-WITH-YOUR-UUID'
def verify_design(rows):
    assert len(rows)==len({r['noise'] for r in rows})==128
    for k in range(4):
        group=[r for r in rows if r['task']==k]
        for a in range(2):
            for name,n in [('wide',2),('deep',4)]:
                x=[r for r in group if r[name]==a]
                assert len(x)==16 and sum(r['block']==0 for r in x)==8
                assert len({r['seed'] for r in x})==16//n
                for s in {r['seed'] for r in x}:
                    assert len({r['rep'] for r in x if r['seed']==s})==n
            for b in range(2):
                assert sum(r['wide']==a and r['deep']==b for r in group)==8
    # Derived entropy windows carry the original training IDs, not new episodes.
    derived=pool.parent/'entropy_pools/episodes.csv'
    assert sha(derived)=='425639fb9b61899376517e9e58f117ff3da4a0327b6ce81e1ca3cea4ed4e8fdc'
    full=read(pool/'episodes.csv')
    proj=lambda r:tuple(r[k] for k in ('seed','rep','task','ok','n'))
    assert [proj(r) for r in read(derived) if r['pool']=='breadth' and r['window']=='full']==[proj(r) for r in full]
    trainids={str(r['seed']) for r in rows}
    testids={str(113100+100*k+i) for k in range(4) for i in range(6)}
    for path in pool.parent.glob('*/episodes.csv'):
        seen={r['seed'] for r in read(path) if 'seed' in r}
        if path.parent!=pool and path!=derived:assert not (seen & trainids),path
        if path.parent.name!='clause_eval':assert not (seen & testids),path

def source(mode):
    assert mode=='new'
    spec=design();verify_design(spec)
    assert sha(pool/'design.csv')=='83a988bd7c8203afc4f3d61f67d210824c00898fb47c65b4babd0dd593714ad7'
    assert len(read(pool/'audit.csv'))==16
    assert read(pool/'design.csv')==[{k:str(v) for k,v in r.items()} for r in spec]
    rows=read(pool/'episodes.csv');assert len(rows)==len(spec)
    data=[]
    for r,d in zip(rows,spec):
        k,s,j=d['task'],d['seed'],d['rep'];path=pool/'raw'/f'{s}_{j}.npz'
        assert r=={key:str(val) for key,val in check(path,k,s,j).items()}
        with np.load(path,allow_pickle=False) as x:
            ix=x['idx'];data.append(dict(h=x['hidden'],z=x['logits'][ix],ids=x['ids'][ix]))
        d.update(y=int(r['ok']),steps=int(r['n']),frames=int(r['frames']),sig=r['initial'])
    return pool,spec,data


def texts(k):
    s=tasks[k][1]
    if k<2:
        a,b=s.rsplit(' and ',1)
        assert b=='close it'
        return a,('close the bottom drawer of the cabinet','close the microwave')[k]
    a,b=s.split(' and put the ',1)
    return a,'put the '+b

def fixed(p,rows,create):
    if not p.exists():
        assert create
        save(p,rows)
    assert read(p)==[{k:str(v) for k,v in r.items()} for r in rows]

def provenance(create=False):
    assert sha(pool/'episodes.csv')=='83fe6081568159a180bc19989bec7544da16bd7ad356ec4ad1d41b85c610c5a2'
    assert sha(ref/'updates.csv')=='fe2a9ae1769f8b230a597a44231f8d8cfbd18c6698c6d40e66107aecedb34235'
    for r in read(ref/'source.csv'):assert sha(Path(r['path']))==r['sha256']
    items=[pool.parent/'entropy_pools/episodes.csv',pool/'episodes.csv',pool/'design.csv',ref/'updates.csv',ref/'verified.csv']
    items+=[root.parent/s for s in ('clause_protocol.md','clause_fit.py','clause_eval.py','start_clause.sh','after_sign.sh','breadth_train.py','branch_train.py','expand.py','breadth.py','verify.py','draw_check.py','decode_audit.py','stage_eval.py','branch.py','kitchen_events.py','branch_audit.py')]
    items+=list(map(Path,['native/launch.sh','native/policy.py','native/fit.py','teacher/collect.py','pcsd/evaluate.py']))
    if create:root.mkdir(exist_ok=True)
    fixed(root/'source.csv',[dict(path=p,sha256=sha(p)) for p in items],create)
    fixed(root/'prompts.csv',[dict(task=k,full=tasks[k][1],first=texts(k)[0],second=texts(k)[1]) for k in range(4)],create)
    print('sources',sha(root/'source.csv'),sha(root/'prompts.csv'),flush=True)

def rank(v):
    v=np.asarray(v);assert np.isfinite(v).all() and v.ndim==1 and len(v)
    _,inv,c=np.unique(v,return_inverse=True,return_counts=True)
    w=.5+(np.cumsum(c)-.5*c)[inv.reshape(-1)]/len(v)
    assert abs(w.mean()-1)<1e-10 and w.min()>.5 and w.max()<1.5
    return w

def signals(a,b,z):
    def lp(x):return torch.from_numpy(x).double().log_softmax(-1)
    p,q,h=map(lp,(a,b,z));m=torch.logaddexp(p,q)-np.log(2.)
    js=.5*((p.exp()*(p-m)+q.exp()*(q-m)).sum(-1).mean(-1))
    ent=-(h.exp()*h).sum(-1).mean(-1)
    assert js.min()>-1e-10 and js.max()<=np.log(2)+1e-10 and ent.min()>=0
    return js.clamp_min(0).numpy(),ent.numpy()

def tests():
    np.testing.assert_allclose(rank([2,2,0,4]),[1,1,.625,1.375])
    np.testing.assert_allclose(rank([3]*5),1)
    a=np.zeros((2,7,256));b=a.copy();b[:,:,1]=8
    np.testing.assert_allclose(signals(a,a,a)[0],0,atol=1e-12)
    assert np.all(signals(a,b,a)[0]>.1)
    np.testing.assert_allclose(signals(a,b,a)[0],signals(b,a,a)[0])
    assert len({p for k in range(4) for p in texts(k)})==8
    print('rank, ties, JS and sub-instruction checks passed')

def query():
    from fit import predict,prompts,Native
    pi=Native();rows=read(pool/'episodes.csv')
    assert len(rows)==128
    index=root/'cache.csv';done=read(index) if index.exists() else []
    assert [int(r['task']) for r in done]==list(range(len(done)))
    for k in range(4):
        path=root/f'task{k}.npz'
        if k<len(done):
            assert sha(path)==done[k]['sha256'];continue
        assert not path.exists()
        part=[r for r in rows if int(r['task'])==k];assert len(part)==32
        imgs=[];ids=[];keys=[]
        for r in part:
            f=Path(r['file']);assert sha(f)==r['sha256']
            with np.load(f,allow_pickle=False) as x:
                ix=x['idx'];imgs.append(x['rgb']);ids.append(x['ids'][ix])
                keys.extend((int(r['seed']),int(r['rep']),int(t)) for t in ix)
        imgs=np.concatenate(imgs);ids=np.concatenate(ids)
        assert ids.shape==(len(imgs),7) and ids.min()>=31744 and ids.max()<32000
        start=time.monotonic();preds=[]
        for s in texts(k):
            prompts.append(s)
            try:q=predict(pi,imgs,ids,-1)
            finally:prompts.pop()
            assert q.shape==(len(ids),7,256) and np.isfinite(q).all()
            preds.append(q);print('scored',k,s,len(ids),round(time.monotonic()-start,2),flush=True)
        tmp=path.with_suffix('.part.npz')
        np.savez(tmp,first=preds[0],second=preds[1],key=np.array(keys),ids=ids)
        tmp.replace(path)
        done.append(dict(task=k,frames=len(ids),queries=2*len(ids),seconds=time.monotonic()-start,sha256=sha(path)))
        save(index,done)
    print('verified query manifest',sha(index))

def factors(spec,data):
    entries=read(root/'cache.csv');assert len(entries)==4
    weights=[];log=[]
    for k,row in enumerate(entries):
        f=root/f'task{k}.npz';assert int(row['task'])==k and sha(f)==row['sha256']
        with np.load(f,allow_pickle=False) as x:
            a,b,ids,keys=[x[name] for name in ('first','second','ids','key')]
        off=0
        for i,r in enumerate(spec):
            if r['task']!=k:continue
            n=r['frames'];sl=slice(off,off+n);off+=n
            assert i==len(weights)
            np.testing.assert_array_equal(keys[sl],[(r['seed'],r['rep'],8*j) for j in range(n)])
            np.testing.assert_array_equal(ids[sl],data[i]['ids'])
            js,h=signals(a[sl],b[sl],data[i]['z'])
            w=rank(js);shift=np.roll(w,n//2);entropy=rank(h)
            assert w.std()>0 and not np.array_equal(w,shift)
            weights.append(dict(js=w,shift=shift,entropy=entropy))
            log.extend(dict(task=k,seed=r['seed'],rep=r['rep'],step=j*8,js=js[j],entropy=h[j],w=w[j],shift=shift[j],entropy_w=entropy[j]) for j in range(n))
        assert off==len(ids)==int(row['frames'])
    fixed(root/'frames.csv',log,True)
    print('aligned',len(log),'frames',len(weights),'episodes',flush=True)
    return weights

def fit():
    _,spec,data=source('new');weights=factors(spec,data)
    jobs=[(arm,f) for arm in arms for f in range(2)]
    path=root/'updates.csv';done=read(path) if path.exists() else []
    assert [r['name'] for r in done]==[f'{a}_{f}' for a,f in jobs[:len(done)]]
    for j,(arm,f) in enumerate(jobs):
        name=f'{arm}_{f}';folder=root/name;folder.mkdir(exist_ok=True)
        ck=folder/'delta.pt';trace=folder/'grpo_trace.csv'
        if j<len(done):
            assert sha(ck)==done[j]['sha256'] and sha(trace)==done[j]['trace'];continue
        assert not ck.exists() and not trace.exists()
        ix,adv,_=assign(spec,'d4',f);b=batch(spec,data,ix,adv)
        mult=torch.tensor(np.concatenate([weights[i][arm] for i in ix]),dtype=torch.float32)
        assert len(ix)==64 and mult.shape==b['adv'].shape
        total=(b['adv'].abs()*b['w']).sum()
        b['adv']*=mult
        assert abs(float((b['adv'].abs()*b['w']).sum()-total))<1e-6
        head,stats=train(b,{},'grpo',folder)
        with torch.no_grad():
            p=b['z'].double().log_softmax(-1)
            q=(b['z'].double()+b['h'].double()@head.double().T).log_softmax(-1)
            actual=float(((p.exp()*(p-q)).sum(-1).mean(1)*b['w'].double()).sum())
            assert 0<actual<=.006001 and abs(actual-stats['kl'])<1e-6
        tmp=ck.with_suffix('.part');torch.save(head,tmp);tmp.replace(ck)
        done.append(dict(name=name,**stats,verified_kl=actual,path=str(ck),sha256=sha(ck),trace=sha(trace)))
        save(path,done);print('verified fit',name,actual,flush=True)
        del b,p,q
    print('verified fits',len(done),sha(path))

if __name__=='__main__':
    args=sys.argv[1:];assert args in (['--prepare'],['--query'],['--fit'],['--check'])
    if args==['--query']:assert os.environ['CUDA_VISIBLE_DEVICES']==uuid
    else:assert os.environ['CUDA_VISIBLE_DEVICES']=='-1' and torch.get_num_threads()<=2
    tests();provenance(args==['--prepare'])
    if args==['--query']:query()
    elif args==['--fit']:fit()
    else:
        _,s,x=source('new')
        for f in range(2):
            ix,ad,_=assign(s,'d4',f);assert len(ix)==64 and any(ad.values())
        print('verified training pool',len(s),sum(r['frames'] for r in s))
