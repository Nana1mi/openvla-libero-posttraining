"""Verify fitted heads and recompute training-set KL in float64 without the trainer."""
from pathlib import Path
import sys
import numpy as np
import torch
from verify import read,save,sha

@torch.no_grad()
def check(mode):
    assert mode in ('rehearsal','kitchen') and not torch.cuda.is_available()
    folder=Path('horizon/risk_train')/mode
    inputs,=read(folder/'inputs.csv');status,=read(folder/'status.csv');groups=read(folder/'groups.csv')
    files=('risk_train','risk_set','full_groups','expand')
    for k in files:assert inputs[k]==sha(Path('horizon')/(k+'.py'))
    if mode=='rehearsal':
        idx=Path('native/base_episodes.csv');expected=8
        records=[dict(r,file=f"native/traces/base_{r['seed']}_{r['rep']}.npz") for r in read(idx)
                 if int(r['seed']) in (83200,83202) and int(r['rep'])<4]
    else:
        idx=Path('horizon/expand/episodes.csv');expected=32
        records=[r for r in read(idx) if int(r['task']) in (0,1)]
    assert sha(idx)==inputs['source'] and len(records)==expected==4*len(groups)
    for g in groups:
        rows=[r for r in records if r['seed']==g['seed']];ys=[int(r['ok']) for r in rows]
        assert sorted(int(r['rep']) for r in rows)==list(range(4)) and sum(ys)==int(g['successes'])
        assert int(g['mixed'])==int(min(ys)!=max(ys))
    mixed=sum(int(g['mixed']) for g in groups);assert mixed==int(status['mixed'])
    if not mixed:
        assert status['status']=='no_mixed_groups' and int(status['trained'])==0 and not (folder/'updates.csv').exists()
        print(mode,'no mixed groups, no policy evaluation authorized');return
    updates=read(folder/'updates.csv');assert status['status']=='trained' and len(updates)==int(status['trained'])
    heads={};details=[]
    for r in updates:
        a=r['arm'];p=Path(r['path']);tr=folder/(a+'_trace.csv')
        assert p==folder/'ck'/(a+'.pt') and sha(p)==r['sha256'] and sha(tr)==r['trace'] and a not in heads
        assert [int(v['step']) for v in read(tr)]==list(range(65)) and float(r['initial_gradient'])>1e-7
        head=torch.load(p,map_location='cpu',weights_only=True).double()
        assert head.shape==(256,4096) and torch.isfinite(head).all() and abs(float(head.norm())-float(r['norm']))<1e-5
        heads[a]=head
    skip=folder/'skipped.csv';skipped=read(skip) if skip.exists() else []
    assert sorted(list(heads)+[r['arm'] for r in skipped])==sorted(('sft','grpo','loo_length','loo','clock','clock_back','age','age_back'))
    for row in skipped:assert row['reason']=='no_signal' or row['reference'] in heads
    for r in records:
        f=Path(r['file']);assert sha(f)==r['sha256']
        with np.load(f) as x:
            h=torch.from_numpy(x['hidden'][::8] if mode=='rehearsal' else x['hidden']).double()
            lp=torch.from_numpy(x['logits'][::8]).double().log_softmax(-1);prob=lp.exp();assert len(h)==len(lp)
            for a,head in heads.items():
                new=(lp+h@head.T).log_softmax(-1);kl=float((prob*(lp-new)).sum(-1).mean())
                details.append(dict(seed=r['seed'],rep=r['rep'],arm=a,frames=len(h),kl=kl))
    for r in updates:
        sub=[d for d in details if d['arm']==r['arm']];assert sum(d['frames'] for d in sub)==int(r['frames'])
        actual=np.mean([d['kl'] for d in sub]);assert 0<actual<=.006001 and abs(actual-float(r['kl']))<1e-6
        print(mode,r['arm'],actual,flush=True)
    save(folder/'verified.csv',details)

if __name__=='__main__':check(sys.argv[1])
