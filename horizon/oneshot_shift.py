"""Locked secondary CPU audit of output-row changes. Never run before both stages finish."""
from pathlib import Path
from statistics import mean
import os, sys, math
import torch
import numpy as np
from oneshot_fit import root, load_state, read, sha, fixed, checkpoint
import oneshot_check as check

assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
torch.set_num_threads(1)

def score(p,q):
    a=p.exp();b=q.exp()
    kl=(a*(p-q)).sum(-1)
    tv=(a-b).abs().sum(-1)/2
    h=-(b*q).sum(-1)
    change=(p.argmax(-1)!=q.argmax(-1)).double()
    return dict(KL=float(kl.mean()),TV=float(tv.mean()),top1_change=float(change.mean()),
                H=float(h.mean()),gripper_TV=float(tv[:,6].mean()),
                motion_TV=float(tv[:,:6].mean()),first100_TV=float(tv[:100].mean()))

def self_test():
    p=torch.tensor([.2,.8],dtype=torch.float64).log().repeat(104,7,1)
    r=score(p,p)
    assert r['KL']==0 and r['TV']==0 and r['top1_change']==0
    z=score(p,p.flip(-1))
    assert abs(z['KL']-.6*math.log(4))<1e-10 and abs(z['TV']-.6)<1e-10 and z['top1_change']==1
    print('synthetic identity and categorical shift checks passed')

def ready():
    return all((root/f).is_file() for f in ('decision.csv','round2_cold.csv','round2_costs.csv','round2_order_summary.csv')) and (root.parent/'ledger_oneshot_final.csv').is_file()

@torch.no_grad()
def main():
    if not ready():raise SystemExit('No complete terminal checks; no data analyzed')
    check.plan();check.init();check.panel(2)
    labels=list('ABS')+[a+str(k) for k in (1,2) for a in 'CDEFG']
    weights={a:load_state(a)['delta'] for a in labels}
    # Identical logged contexts from the original frozen policy for every comparison.
    pairs=[('A','B'),('A','S')]+[(check.base[a],a+str(k)) for k in (1,2) for a in 'CDEFG']
    pairs+=[(a+'1',a+'2') for a in 'CDEFG']
    pairs+=[('A','F1'),('A','F2'),('D2','F2'),('E2','F2'),('G2','F2'),('C2','F2')]
    assert len(set(pairs))==len(pairs)
    records=check.episodes('eval_A','A',0);assert len(records)==24
    rows=[]
    for r in records:
        f=Path(r['file']);assert sha(f)==r['sha256']
        with np.load(f,allow_pickle=False) as z:
            base=torch.from_numpy(z['logits']).float()
            hidden=torch.from_numpy(z['hidden']).float()
            assert base.shape==(int(r['n']),7,256) and len(base)>=100
            assert torch.equal(base,torch.from_numpy(z['old']))
            distributions={a:(base+hidden@w.T).double().log_softmax(-1) for a,w in weights.items()}
            for u,v in pairs:
                x=score(distributions[u],distributions[v])
                assert x['KL']>=-1e-12 and 0<=x['TV']<=1
                rows.append(dict(seed=r['seed'],n=r['n'],reference=u,target=v,**x))
    summary=[]
    for u,v in pairs:
        sub=[r for r in rows if (r['reference'],r['target'])==(u,v)]
        assert len(sub)==len({q['seed'] for q in sub})==24
        summary.append(dict(reference=u,target=v,delta_norm=float((weights[v]-weights[u]).norm()),
            **{key:mean(r[key] for r in sub) for key in list(sub[0])[4:]}))
    fixed(root/'terminal_shift.csv',rows);fixed(root/'terminal_shift_summary.csv',summary)
    print('verified fixed-context shift',len(records),len(pairs),len(rows))

if __name__=='__main__':
    if sys.argv[1:]==['--test']:self_test()
    elif not sys.argv[1:]:main()
    else:raise ValueError(sys.argv)
