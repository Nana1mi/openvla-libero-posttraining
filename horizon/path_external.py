"""Replay seven fixed path heads on disjoint historical layouts. No outcomes for tuning."""
from pathlib import Path
import os
import numpy as np
import torch
from grip_partition import store,read,sha,binary
from path_support import histories
from swap_fit import pool
from path_train import arms
from expand import check

root=Path('horizon/prefix_paths');out=root/'external'
other=Path('horizon/expand/episodes.csv')


def load_heads():
    assert sha(root/'weights.csv')=='5a37ab98f3e39f76e14c1df0d8e14643f3c310a294501628965285df543cd551'
    heads={}
    for row in read(root/'weights.csv'):
        path=Path(row['path']);assert sha(path)==row['sha256']
        heads[row['arm']]=torch.load(path,map_location='cpu',weights_only=True).double()
    assert list(heads)==arms[1:]
    return heads


def batches():
    b,probe=pool(1);_,fit=pool(0);assert fit.isdisjoint(probe)
    for seed in sorted(b['seed'].unique().tolist()):
        for j in range(6):
            ix=(b['seed']==seed)&(b['rep']==j);k,=b['task'][ix].unique().tolist()
            yield 'probe',k,seed,j,b['h'][ix],b['z'][ix],[b[key][ix] for key in ('pos','neg')]
    del b,fit,probe,_
    for seed,j,h,p,ids,stop,hit,y in histories():
        yield 'full',0,seed,j,h,p,None
        yield 'reach',0,seed,j,h[:stop],p[:stop],None
    assert sha(other)=='c16b1d7b5bbc901da54eb67d0e230ebfcdb7afa4b2eec3cc0eb57d631e403794'
    for r in read(other):
        f=Path(r['file']);k,seed,j=[int(r[x]) for x in ('task','seed','rep')]
        assert r=={a:str(v) for a,v in check(f,k,seed,j).items()}
        with np.load(f,allow_pickle=False) as data:
            yield 'other_stride8',k,seed,j,torch.from_numpy(data['hidden']),torch.from_numpy(data['logits'][data['idx']]),None


def metrics(p,d,qs):
    new=(p+d).log_softmax(-1);diff=new-p;cost=-(p.exp()*diff).sum(-1)
    assert float(cost.min())>-1e-10
    tv=.5*(p.exp()-new.exp()).abs().sum(-1)
    change=(binary(new[:,6])[:,0].exp()-binary(p[:,6])[:,0].exp()).abs()
    assert (change<=tv[:,6]+1e-12).all()
    result=dict(kl=float(cost.mean()),translation=float(cost[:,:3].mean()),rotation=float(cost[:,3:6].mean()),
                grip=float(cost[:,6].mean()),tv=float(tv.mean()),switch=float(change.mean()))
    if qs is not None:
        a,b=[(q.exp()*diff).sum(-1).mean() for q in qs]
        margin=((qs[0].exp()-qs[1].exp())*d).sum(-1).mean()
        assert abs(float(a-b-margin))<1e-11
        result.update(positive=float(a),alternative=float(b),margin=float(margin))
    else:result.update(positive='',alternative='',margin='')
    return result


def average(rows):
    return {k:sum(r[k] for r in rows)/len(rows) if rows[0][k]!='' else '' for k in list(rows[0])[6:]}


@torch.no_grad()
def run():
    heads=load_heads();details=[];layouts=[];summary=[]
    seeds={int(r['seed']) for r in read(root/'index.csv')};assert len(seeds)==8
    for name,k,s,j,h,z,targets in batches():
        assert s not in seeds and len(h)==len(z)>0
        h=h.double();p=z.double().log_softmax(-1)
        qs=None if targets is None else [t.double().log_softmax(-1) for t in targets]
        for a,u in heads.items():
            details.append(dict(pool=name,task=k,seed=s,rep=j,frames=len(h),arm=a,**metrics(p,h@u.T,qs)))
    for name,count,reps in [('probe',8,6),('full',4,8),('reach',4,8),('other_stride8',16,4)]:
        for a in heads:
            rows=[r for r in details if r['pool']==name and r['arm']==a];ss=sorted({r['seed'] for r in rows})
            assert len(ss)==count and len(rows)==count*reps
            for s in ss:
                group=[r for r in rows if r['seed']==s];assert sorted(r['rep'] for r in group)==list(range(reps))
                layouts.append(dict(pool=name,task=group[0]['task'],seed=s,reps=reps,frames=sum(r['frames'] for r in group),arm=a,**average(group)))
            agg=average(layouts[-count:]);assert abs(agg['kl']-average(rows)['kl'])<1e-12
            summary.append(dict(pool=name,arm=a,layouts=count,episodes=count*reps,frames=sum(r['frames'] for r in rows),**agg))
            print(name,a,round(agg['kl'],8),agg['margin'],flush=True)
    files=[Path(__file__),root/'index.csv',root/'weights.csv',other,Path('native/base_episodes.csv'),
           Path('pcsd/manifest.csv'),Path('pcsd/segment/manifest.csv')]
    for name,rows in [('traces',details),('layouts',layouts),('summary',summary),('sources',[dict(path=str(p),sha256=sha(p)) for p in files])]:
        store(out,name,rows)


if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1' and torch.get_num_threads()<=2
    run()
