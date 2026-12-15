"""Train an additional matched prompt triplet on the disjoint historical single-step pool."""
import os,fcntl,sys
from pathlib import Path
import torch
from swap_fit import pool,targets,distill,sets
from verify import sha,read,save
from pairing_fit import fixed
from noise_design import rejection,binomial
root=Path('horizon/prompt_repeat')
arms=['positive','other','common']

def prepare():
    train,keys=pool(1);old,orig=pool(0)
    assert not keys.intersection(orig) and len(train['h'])==1135
    assert set(train['seed'].tolist()).isdisjoint(old['seed'].tolist())
    assert len(set(train['seed'].tolist()))==8
    for s in train['seed'].unique():
        for j in range(6):
            ix=(train['seed']==s)&(train['rep']==j)
            assert abs(float(train['w'][ix].sum())-1/48)<1e-7
    for n in (16,24):
        for d,effect in ((.25,.1),(.25,.25),(.4,.15)):
            print('hypothetical exact sign power',n,d,effect,sum(v*rejection(i,.5+.5*effect/d) for i,v in enumerate(binomial(n,d))))
    origin=sets[1][1];ref=origin/'ck/opsd.pt'
    assert sha(ref)==next(r['sha256'] for r in read(origin/'manifest.csv') if r['file']==str(ref))
    files=[Path(__file__),*[root.parent/x for x in ('rep.py','swap_fit.py','readout.py','coverage_probe.py')],origin/'manifest.csv',sets[0][1]/'manifest.csv',ref]
    binding=[dict(path=str(f),sha256=sha(f)) for f in files]
    fixed(root/'source.csv',binding)
    return train,torch.load(ref,map_location='cpu',weights_only=True)

def run():
    b,ref=prepare();teachers=targets(b);index=root/'triplet.csv'
    done=read(index) if index.exists() else []
    assert [r['arm'] for r in done]==arms[:len(done)]
    for i,a in enumerate(arms):
        t=root/(a+'_train.csv');m=root/(a+'_update.csv');p=root/(a+'.pt')
        if i<len(done):
            r=done[i];assert r['sha256']==sha(p) and r['trace']==sha(t) and r['metrics']==sha(m)
            continue
        assert not (p.exists() or m.exists() or t.exists())
        w=distill(b,b['y']>=0,a,root,teacher=teachers[a])
        if a=='positive':
            err=float((w-ref).norm()/ref.norm());print('positive replay relative L2',err);assert err<.002
        tmp=p.with_suffix('.part');torch.save(w,tmp);tmp.replace(p)
        done.append(dict(arm=a,path=str(p),sha256=sha(p),trace=sha(t),metrics=sha(m)))
        save(index,done)
    for r in done:
        w=torch.load(r['path'],map_location='cpu',weights_only=True).double()
        assert w.shape==(256,4096) and torch.isfinite(w).all()
        assert [int(x['step']) for x in read(root/(r['arm']+'_train.csv'))]==list(range(65))
        old=b['z'].double().log_softmax(-1);new=(b['z'].double()+b['h'].double()@w.T).log_softmax(-1)
        kl=float(b['w'].double()@(old.exp()*(old-new)).sum(-1).mean(1))
        m,=read(root/(r['arm']+'_update.csv'))
        assert abs(kl-float(m['kl']))<1e-6 and 0<kl<.006001
        assert int(m['updates'])==64 and int(m['rows'])==1135
        print(r['arm'],kl)
    print('verified prompt repeat training',sha(index))

if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1' and torch.get_num_threads()<=2 and sys.argv[1:]==['--fit']
    root.mkdir(exist_ok=True);lock=(root/'.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    run()
