"""Two-factor logit replay for the last action command under coupled prefixes."""
import os,sys
from pathlib import Path
import torch
import numpy as np
from grip_partition import root,binary,store,check,read,sha
from prefix_paths import cache,root as panel,selection


def switch(z):
    prob=binary(z.double().log_softmax(-1))[...,0].exp()
    torch.testing.assert_close(prob,z.double().softmax(-1)[...,:65].sum(-1),rtol=0,atol=1e-12)
    return prob


def split(pp,qp,pq,qq):
    # First letter: prompt at the last token. Second letter: source of first six tokens.
    direct=((qp-pp)+(qq-pq))/2
    via=((pq-pp)+(qq-qp))/2
    total=qq-pp;interaction=(qq-pq)-(qp-pp)
    torch.testing.assert_close(total,direct+via,atol=1e-12,rtol=0)
    cancellation=(direct.abs()+via.abs()-total.abs())/2
    assert cancellation.min()>=-1e-12
    return dict(pp=pp,qp=qp,pq=pq,qq=qq,total=total,direct=direct,via=via,
                interaction=interaction,abs_total=total.abs(),abs_direct=direct.abs(),
                abs_via=via.abs(),abs_interaction=interaction.abs(),cancel=cancellation,
                direct_at_p=(qp-pp).abs(),direct_at_q=(qq-pq).abs())


def unit():
    check()
    t=torch.tensor([[0.,1.,0.,1.],[0.,0.,1.,1.],[.5,1.,0.,.5],[0.,0.,0.,1.]],dtype=torch.float64)
    d=split(*t.T)
    for k,v in [('direct',[1,0,.5,.5]),('via',[0,1,-.5,.5]),('cancel',[0,0,.5,0]),('interaction',[0,0,0,1])]:
        assert torch.equal(d[k],t.new_tensor(v))
    z=torch.full((256,256),-100.,dtype=torch.float64);z.fill_diagonal_(0)
    assert torch.equal(switch(z)>.5,torch.arange(256)<65)
    print('passed crossed factors and all command classes')


@torch.no_grad()
def run():
    b=cache(None);index=read(panel/'index.csv');assert len(index)==8
    p,q=[switch(torch.from_numpy(b[key][:,:,6])) for key in ('z','pos')]
    values=split(p[1],q[1],p[2],q[2]);ids=torch.from_numpy(b['ids']).long()
    same=(ids[1,:,:6]==ids[2,:,:6]).all(-1)
    assert not values['via'][same].any() and not values['interaction'][same].any()
    values.update(same_prefix=same.double(),logged=(q[0]-p[0]).abs())
    frames=[];layouts=[];off=0
    for r in index:
        n=int(r['frames']);s=int(r['seed']);task=int(r['task']);sl=slice(off,off+n)
        assert np.all(b['w'][sl]==1/(8*n))
        with np.load(panel/f'{s}.npz',allow_pickle=False) as x:
            u=torch.from_numpy(x['u'][:,6]).double();assert len(u)==n
            for j,prob in [(1,p[1,sl]),(2,q[2,sl])]:
                actual=ids[j,sl,6]<31809
                assert (((u<=prob)==actual)|((u-prob).abs()<=2e-6)).all()
            for j,t in enumerate(x['step']):
                frames.append(dict(seed=s,task=task,step=int(t),**{k:float(v[off+j]) for k,v in values.items()}))
        layouts.append(dict(seed=s,task=task,frames=n,**{k:float(v[sl].mean()) for k,v in values.items()}));off+=n
    assert off==152 and len(frames)==152 and len({r['seed'] for r in layouts})==8
    summary=[]
    for task in [-1,0,1]:
        group=[r for r in layouts if task==-1 or r['task']==task];assert len(group)==(8 if task==-1 else 4)
        result=dict(task=task,layouts=len(group),**{k:np.mean([r[k] for r in group]) for k in values})
        if task==-1:
            for k,v in values.items():assert abs(result[k]-float(v@torch.from_numpy(b['w'])))<1e-12
        print(result);summary.append(result)
    files=[Path(__file__),panel/'index.csv',selection,Path('horizon/grip_partition.py'),Path('horizon/prefix_paths.py')]
    for key,data in [('source',[dict(path=str(f),sha256=sha(f)) for f in files]),('frames',frames),('layouts',layouts),('summary',summary)]:
        store(root/'cross',key,data)


if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1' and torch.get_num_threads()<=2
    assert sys.argv[1:] in (['--check'],['--run']);unit()
    if sys.argv[1]=='--run':run()
