"""Same-prefix conditional drift, using historical frozen-policy traces only."""
from pathlib import Path
import sys
import torch
import numpy as np
from verify import read,save,sha

@torch.no_grad()
def audit(job):
    folder=Path('horizon')/job;rows=[];weights={}
    for r in read(folder/'weights.csv'):
        p=Path(r['path']);assert sha(p)==r['sha256']
        weights[r['arm']]=torch.load(p,map_location='cpu',weights_only=True)
    pool=read(Path('native/base_episodes.csv'))
    assert len(pool)==32 and len({(r['seed'],r['rep']) for r in pool})==32
    for r in pool:
        seed=int(r['seed']);rep=int(r['rep']);assert 83200<=seed<83204 and r['arm']=='base'
        p=Path('native/traces')/f'base_{seed}_{rep}.npz';assert sha(p)==r['sha256']
        with np.load(p) as x:
            h=torch.as_tensor(x['hidden']).float();z=torch.as_tensor(x['logits']).float()
            assert len(z)==int(r['n'])==len(h) and z.shape[1:]==(7,256)
            old=z.log_softmax(-1);probs=old.exp()
            first=np.flatnonzero(x['post'][:,-2:].sum(1)>=1)
            stop=int(first[0]+1) if len(first) else len(z)
            for arm,d in weights.items():
                new=(z+h@d.T).log_softmax(-1)
                kl=(probs*(old-new)).sum(-1);tv=.5*(probs-new.exp()).abs().sum(-1)
                mode=(old.argmax(-1)!=new.argmax(-1)).float()
                assert torch.isfinite(new).all() and kl.min()>-1e-5
                for phase,m in [('before',slice(0,stop)),('after',slice(stop,None)),('start',slice(0,80))]:
                    if len(kl[m])==0:continue
                    rows.append(dict(seed=seed,rep=rep,arm=arm,phase=phase,n=len(kl[m]),kl=kl[m].mean().item(),tv=tv[m].mean().item(),mode=mode[m].mean().item(),xyz=kl[m,:3].mean().item(),rot=kl[m,3:6].mean().item(),grip=kl[m,6].mean().item()))
    save(folder/'drift_traces.csv',rows);summary=[]
    for arm in weights:
        for phase in ('before','after','start'):
            groups=[[r for r in rows if r['arm']==arm and r['phase']==phase and r['seed']==s] for s in range(83200,83204)]
            groups=[g for g in groups if g]
            mean=lambda k:np.mean([np.mean([r[k] for r in g]) for g in groups])
            summary.append(dict(arm=arm,phase=phase,layouts=len(groups),traces=sum(map(len,groups)),**{k:mean(k) for k in ('kl','tv','mode','xyz','rot','grip')}))
    save(folder/'drift.csv',summary)
    for r in summary:print(r['arm'],r['phase'],r['layouts'],r['traces'],*(round(r[k],6) for k in ('kl','tv','mode')))

if __name__=='__main__':audit(sys.argv[1])
