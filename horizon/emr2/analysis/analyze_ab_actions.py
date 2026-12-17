import numpy as np, csv
from pathlib import Path
root=Path(__file__).resolve().parents[2] / 'oneshot'
def load_npz(tag,seed):
    for b in ['block00','block12']:
        p=root/tag/b/(str(seed)+'_0.npz')
        if p.exists():
            with np.load(p,allow_pickle=False) as z:
                return dict(ids=z['ids'],actions=z['actions'],ok=int(z['ok']),n=len(z['ids']),old=z['old'][0],logits=z['logits'][0])
    raise FileNotFoundError((tag,seed))
rows=[]
for seed in range(192100,192124):
    a=load_npz('eval_A',seed); b=load_npz('eval_B',seed)
    # first step difference
    tok=(a['ids'][0]!=b['ids'][0])
    dact=np.abs(a['actions'][0]-b['actions'][0])
    rows.append((seed,a['ok'],b['ok'],tok.sum(),tok[:6].sum(),bool((a['actions'][0,6]>0)!=(b['actions'][0,6]>0)),float(dact[:6].max()),a['n'],b['n']))
print('seed A B tokdiff motiondiff gripdiff maxactdiff nA nB')
for r in rows: print(*r)
print('first-step token diff mean',np.mean([r[3] for r in rows]),'any diff',sum(r[3]>0 for r in rows))
