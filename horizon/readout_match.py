"""Cross-fit common movement using the other layouts of the historical probe."""
import os
import numpy as np
import torch
from readout import dataset,methods,root
from readout_check import heads,immutable,projected
from coverage_probe import kl
from verify import sha


@torch.no_grad()
def run():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1' and torch.get_num_threads()<=2
    assert sha(root/'updates.csv')=='5bd20f7dd731d4b3158d265131a9b259b71a3aedb1734e9fb7ee0b53e5b41ad4'
    weights,_=heads();b,_=dataset(1);ids=b['seed'];w=b['w'].double()
    lp=b['z'].double().log_softmax(-1);q=b['pos'].double().log_softmax(-1)
    seeds=ids.unique().tolist();assert len(seeds)==8
    rows=[];summary=[]
    for m in methods:
        d={k:projected(b['h'],k+'_'+m,weights[k+'_'+m]) for k in ('full','lora','silu')}
        # Each held layout is evaluated at the smallest average drift of the other seven.
        for s in seeds:
            held=ids==s;train=~held;assert held.any() and int(ids[train].unique().numel())==7
            wc=w[train]/w[train].sum();wt=w[held]/w[held].sum()
            old=lp[train];test=lp[held];teacher=q[held]
            def drift(u,scale):return float(wc@kl(old,(old+scale*u).log_softmax(-1)))
            orig={k:drift(v[train],1.) for k,v in d.items()};target=min(orig.values())
            for kind,v in d.items():
                u=v[train];lo,hi=0.,1.
                if orig[kind]==target:lo=1.
                else:
                    for _ in range(19):
                        x=(lo+hi)/2
                        if drift(u,x)>target:hi=x
                        else:lo=x
                fit=drift(u,lo);assert 0<=target-fit<5e-8
                at=lambda scale:(test+scale*v[held]).log_softmax(-1)
                r=dict(method=m,kind=kind,hold=s,task=int(b['task'][held][0]),scale=lo,target=target,calibrated=fit)
                for label,x in [('raw',1.),('matched',lo)]:
                    cur=at(x);r[label+'_drift']=float(wt@kl(test,cur));r[label+'_gain']=float(wt@(kl(test,teacher)-kl(cur,teacher)))
                rows.append(r)
        for kind in d:
            use=[r for r in rows if r['method']==m and r['kind']==kind]
            ref=[r for r in rows if r['method']==m and r['kind']=='full']
            assert [r['hold'] for r in use]==[r['hold'] for r in ref]==seeds
            stats={k:float(np.mean([r[k] for r in use])) for k in ('scale','raw_drift','matched_drift','raw_gain','matched_gain')}
            wins=sum(x['matched_gain']>y['matched_gain'] for x,y in zip(use,ref))
            summary.append(dict(method=m,kind=kind,**stats,wins_vs_full=wins));print(summary[-1],flush=True)
    immutable('movement_folds',rows);immutable('movement',summary)
    print('verified movement',sha(root/'movement.csv'))


if __name__=='__main__':run()
