"""Separate overall positive mass from allocation among successes, holding KL weights fixed."""
import os,sys,fcntl
from pathlib import Path
import numpy as np
import torch
from breadth_train import source,assign,batch,read,save,sha
from risk_train import train
from pairing_fit import fixed,prev

root=Path('horizon/duration')
arms=('episode','mass','allocation','horizon')


def labels(spec,fold):
    ix,a,_=assign(spec,'d4',fold)
    pos=[i for i in ix if a[i]>0]
    frac={i:spec[i]['frames']/65 for i in ix}
    c=sum(a[i]*frac[i] for i in pos)/sum(a[i] for i in pos)
    assert 0<c<1 and all(frac[i]==1 for i in ix if not spec[i]['y'])
    records=[]
    for i in ix:
        r=spec[i];v=a[i];d=frac[i]
        assert 0<r['steps']<=520 and r['frames']==(r['steps']+7)//8
        records.append(dict(fold=fold,task=r['task'],seed=r['seed'],rep=r['rep'],ok=r['y'],steps=r['steps'],
                            frames=r['frames'],c=c,episode=v,mass=v*c if v>0 else v,
                            allocation=v*d/c if v>0 else v,horizon=v*d))
    totals={k:sum(max(0,r[k]) for r in records) for k in arms}
    assert abs(totals['episode']-totals['allocation'])<1e-11
    assert abs(totals['mass']-totals['horizon'])<1e-11
    assert all(len({r[k] for k in arms})==1 for r in records if r['episode']<=0)
    print('fold',fold,'c',c,'positive totals',totals,flush=True)
    return ix,records


def main(fit):
    pool,spec,data=source('rehearsal')
    baseline=prev/'updates.csv'
    assert sha(baseline)=='462082f206b9893f6519f92c848f2bd8d623cd6772aadd92bc12671242290d6c'
    files=[Path(__file__),Path('horizon/risk_train.py'),Path('horizon/breadth_train.py'),
           Path('horizon/breadth/design.csv'),pool/'episodes.csv',baseline]
    fixed(root/'source.csv',[dict(path=str(p),sha256=sha(p)) for p in files])
    plans=[labels(spec,f) for f in range(2)]
    fixed(root/'labels.csv',[r for _,rows in plans for r in rows])
    if not fit:return
    index=root/'updates.csv';done=read(index) if index.exists() else []
    jobs=[(a,f) for a in arms for f in (0,1)]
    assert [r['name'] for r in done]==[f'{a}_{f}' for a,f in jobs[:len(done)]]
    for j,(a,f) in enumerate(jobs):
        name=f'{a}_{f}';folder=root/name;folder.mkdir(exist_ok=True)
        dst=folder/'delta.pt';trace=folder/'grpo_trace.csv'
        if j<len(done):
            assert sha(dst)==done[j]['sha256'] and sha(trace)==done[j]['trace'];continue
        assert not dst.exists() and not trace.exists()
        ix,rows=plans[f];b=batch(spec,data,ix,{i:r[a] for i,r in zip(ix,rows)})
        # The risk trainer uses episode weights for KL even with non-centered policy weights.
        b['grpo']=b['adv'];head,row=train(b,'grpo',folder)
        err=''
        if a=='episode':
            ref,=[r for r in read(baseline) if r['name']==f'd4_{f}']
            assert sha(Path(ref['path']))==ref['sha256']
            w=torch.load(ref['path'],map_location='cpu',weights_only=True)
            err=float((head-w).norm()/w.norm());print('replay',name,err,flush=True);assert err<1e-4
        tmp=dst.with_suffix('.part');torch.save(head,tmp);tmp.replace(dst)
        done.append(dict(name=name,path=str(dst),sha256=sha(dst),trace=sha(trace),replay=err,**row))
        save(index,done);print('trained',name,row,flush=True)
    print('verified fits',len(done),sha(index))


if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1' and torch.get_num_threads()<=2
    assert sys.argv[1:] in (['--check'],['--fit'])
    root.mkdir(exist_ok=True);lock=(root/'.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    main(sys.argv[1]=='--fit')
