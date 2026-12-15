"""Teacher-prompt interchangeability controls on the exact original training pool."""
import os
from pathlib import Path
import numpy as np
import torch
from readout import dataset,sets,full_heads
from rep import distill
from verify import read,save,sha

root=Path('horizon/swap')
arms=['positive','other','common','residual']


def pool(which):
    b,keys=dataset(which);neg=[]
    for s in sorted(b['seed'].unique().tolist()):
        ix=b['seed']==s
        with np.load(sets[which][1]/'raw'/f't{s}.npz',allow_pickle=False) as x:
            for k in ('step','rep','pos','ids','z','h'):np.testing.assert_array_equal(x[k],b[k][ix].numpy())
            target=int(x['target']);pre=x['pre'][:,-2:]
            assert (pre[:,target]==0).all() and (pre[:,1-target]==1).all()
            neg.append(torch.tensor(x['neg']).float())
    b['neg']=torch.cat(neg);assert torch.isfinite(b['neg']).all()
    return b,keys


def targets(b):
    p,n=b['pos'],b['neg'];c=(p+n)/2;d=(p-n)/2
    assert not (p.requires_grad or n.requires_grad)
    return dict(positive=p,other=n,common=c,residual=b['z']+d)


def run():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1' and torch.get_num_threads()<=2
    root.mkdir(exist_ok=True);b,keys=pool(0);probe,check=pool(1);assert keys.isdisjoint(check)
    assert len(b['h'])==960 and len(probe['h'])==1135
    files=[Path(__file__),Path('horizon/rep.py'),Path('horizon/readout.py'),Path('horizon/coverage_probe.py')]
    index=[dict(path=str(p),sha256=sha(p)) for p in files+[s[1]/'manifest.csv' for s in sets]]
    if (root/'source.csv').exists():assert read(root/'source.csv')==index
    else:save(root/'source.csv',index)
    ref=full_heads()['full_opsd']['delta'];path=root/'weights.csv';rows=read(path) if path.exists() else []
    assert [r['arm'] for r in rows]==arms[:len(rows)]
    for j,(name,q) in enumerate(targets(b).items()):
        p=root/(name+'.pt');trace=root/f'{name}_train.csv';updates=root/f'{name}_update.csv'
        if j<len(rows):
            r=rows[j];assert sha(p)==r['sha256'] and sha(trace)==r['trace'] and sha(updates)==r['metrics']
            continue
        assert not any(f.exists() for f in (p,trace,updates))
        a=distill(b,b['y']>=0,name,root,teacher=q)
        if not j:
            diff=float((a-ref).norm()/ref.norm());print('positive replay',diff);assert diff<.002
        tmp=p.with_suffix('.part');torch.save(a,tmp);tmp.replace(p)
        rows.append(dict(arm=name,path=str(p),sha256=sha(p),trace=sha(trace),metrics=sha(updates)))
        save(path,rows)
    print('completed swap',len(rows),sha(path))


if __name__=='__main__':run()
