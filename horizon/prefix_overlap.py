"""Fixed-observation prefix support. Only the first step uses unfiltered, equal draws."""
import itertools
from pathlib import Path
import numpy as np
import torch
from coverage_probe import load,sets
from verify import read,save,sha

root=Path('horizon/prefix_overlap')

@torch.no_grad()
def values(z,t,ids):
    assert z.shape==t.shape and ids.shape==z.shape[:-1]
    p=z.double().log_softmax(-1);q=t.double().log_softmax(-1)
    step=(q-p).gather(-1,ids.long()[...,None]).squeeze(-1)
    logratio=torch.zeros_like(step);logratio[:,1:]=step[:,:-1].cumsum(1)
    post=step.cumsum(1)
    # Given the sampled prefix, integrate out the next token exactly.
    rb=torch.minimum(p,q+logratio[...,None]).exp().sum(-1)
    assert torch.isfinite(rb).all() and (rb>=0).all() and (rb<=1+1e-12).all()
    return dict(rb=rb,raw=post.clamp_max(0).exp(),prefix=logratio.clamp_max(0).exp(),
                low=(logratio<np.log(.01)).double(),logratio=logratio,
                fwd=(q.exp()*(q-p)).sum(-1),rev=(p.exp()*(p-q)).sum(-1))

def tests():
    ids=torch.tensor(list(itertools.product(range(2),repeat=7)))
    z=torch.zeros(len(ids),7,2,dtype=torch.float64);z[:,:,0]=1.;z[:,1:,0]-=2*ids[:,:-1]
    t=-.6*z;v=values(z,t,ids)
    def probs(logits):return logits.log_softmax(-1).gather(-1,ids[...,None]).squeeze(-1).exp().cumprod(-1)
    p=probs(z);q=probs(t);mass=p[:,-1];assert abs(float(mass.sum())-1)<1e-12
    for j in range(7):
        true=torch.minimum(p[:,j],q[:,j]).sum()/2**(6-j)
        for key in ('raw','rb'):
            torch.testing.assert_close(mass@v[key][:,j],true,rtol=0,atol=1e-12)
        flip=ids.clone();flip[:,j:]=1-flip[:,j:]
        alt=values(z,t,flip)
        for key in ('rb','prefix','logratio'):
            torch.testing.assert_close(alt[key][:,:j+1],v[key][:,:j+1],rtol=0,atol=0)
    torch.testing.assert_close(values(z,z,ids)['rb'],torch.ones_like(p))
    print('passed exact prefix overlaps on 128 paths; no current/future leakage; identical policies')

def main():
    tests();root.mkdir(exist_ok=True)
    index=Path('horizon/eight/resampled.csv');assert sha(index)=='0062fc77c576613548977e332217d5a6a990ccaf31bd496969da07901d23bc58'
    choice={int(r['seed']):r for r in read(index)};rows=[];summary=[]
    for pool in sets:
        source=pool[0]
        for seed,k,keys,d in load(pool):
            ids=d['ids'].long()-31744;assert ids.min()>=0 and ids.max()<256
            v=values(d['z'],d['pos'],ids);first=d['step']==0
            assert int(first.sum())==6
            torch.testing.assert_close(ids[first][::2],ids[first][1::2],rtol=0,atol=0)
            for key in ('pos','z'):
                torch.testing.assert_close(d[key][first][::2],d[key][first][1::2],atol=0,rtol=0)
            groups={'initial':first&(d['rep']%2==0),'all_frames':d['step']>=0}
            if source=='fit':
                for tag in ('orig','draw'):
                    groups[tag]=d['rep']==int(choice[seed][tag]);assert d['y'][groups[tag]].bool().all()
            for name,ix in groups.items():
                w=torch.zeros_like(d['step'],dtype=torch.float64)
                for j in range(6):
                    take=ix&(d['rep']==j)
                    if take.any():w[take]=1./int(take.sum())
                w/=w.sum();assert torch.isfinite(w).all()
                for j in range(7):
                    row=dict(source=source,group=name,seed=seed,task=k,dimension=j,frames=int(ix.sum()),
                             **{key:float(w@arr[:,j]) for key,arr in v.items()})
                    for key in ('fwd','rev'):
                        row[key+'_low']=float(w@(v[key][:,j]*v['low'][:,j]))
                    rows.append(row)
        for name in ('initial','all_frames','orig','draw'):
            for j in range(7):
                sub=[r for r in rows if r['source']==source and r['group']==name and r['dimension']==j]
                if not sub:continue
                assert len(sub)==8 and len({r['seed'] for r in sub})==8
                summary.append(dict(source=source,group=name,dimension=j,layouts=8,frames=sum(r['frames'] for r in sub),
                    **{key:float(np.mean([r[key] for r in sub])) for key in (*v,'fwd_low','rev_low')}))
    assert len(summary)==42 and len(rows)==336
    save(root/'layouts.csv',rows);save(root/'summary.csv',summary)
    for r in summary:
        if r['dimension'] in (0,2,5,6):print(r['source'],r['group'],r['dimension'],r['frames'],*(round(r[k],5) for k in ('rb','raw','low','logratio')))

if __name__=='__main__':main()
