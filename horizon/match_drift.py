"""Scale existing heads without looking at new rollout outcomes. No extra training."""
from pathlib import Path
import numpy as np
import torch
from verify import read,sha,save

root=Path('horizon/curve')
arms=['sft4','rev4','fwd4','teacher4','self4']

def traces():
    path=Path('native/base_episodes.csv')
    assert sha(path)=='adc5b4a94ce8e26d1386aceb5eb27b715310d7966fcc9b00ff4846349d0fec06'
    rows=read(path)
    assert sorted((int(r['seed']),int(r['rep'])) for r in rows)==[(s,i) for s in range(83200,83204) for i in range(8)]
    for r in rows:
        s=int(r['seed']);i=int(r['rep']);p=Path('native/traces')/f'base_{s}_{i}.npz'
        assert r['arm']=='base' and sha(p)==r['sha256']
        with np.load(p) as x:
            hit=np.flatnonzero(x['post'][:,-2:].sum(1)>=1)
            n=int(hit[0]+1) if len(hit) else len(x['logits'])
            yield s,i,torch.tensor(x['hidden'][:n]).float(),torch.tensor(x['logits'][:n]).double()

@torch.no_grad()
def main():
    index=root/'weights.csv';assert sha(index)=='26757c7c61ab2b4ff79add9995754bc9387d4be3c205503fd4ab5f22cefc45c0'
    heads={};cache=[]
    for r in read(index):
        if r['arm'] in arms:
            p=Path(r['path']);assert sha(p)==r['sha256']
            heads[r['arm']]=torch.load(p,map_location='cpu',weights_only=True)
    assert list(heads)==arms
    for s,i,h,z in traces():
        lp=z.log_softmax(-1)
        cache.append((s,i,lp,lp.exp(),{a:(h@w.T).double() for a,w in heads.items()}))
    def metric(entry,a,scale):
        s,i,lp,p,dz=entry;cur=(lp+scale*dz[a]).log_softmax(-1)
        return float((p*(lp-cur)).sum(-1).mean())
    def fit(a,scale):return np.mean([metric(e,a,scale) for e in cache if e[0]%2==0])
    goal=min(fit(a,1.) for a in arms);assert 0<goal<.006
    rows=[];detail=[]
    for a in arms:
        lo=0.;hi=1.
        for _ in range(21):
            mid=(lo+hi)/2
            if fit(a,mid)<=goal:lo=mid
            else:hi=mid
        assert abs(fit(a,lo)-goal)<1e-8
        for e in cache:
            s,i=e[:2];detail.append(dict(arm=a,seed=s,rep=i,split='check' if s%2 else 'fit',scale=lo,
                                         before=metric(e,a,1.),after=metric(e,a,lo)))
        agg=lambda split,key:np.mean([r[key] for r in detail if r['arm']==a and r['split']==split])
        row=dict(arm=a,scale=lo,norm=float((lo*heads[a]).norm()),target=goal,
                 fit_before=agg('fit','before'),fit_after=agg('fit','after'),
                 check_before=agg('check','before'),check_after=agg('check','after'))
        rows.append(row);print(row,flush=True)
    save(root/'matched_traces.csv',detail);save(root/'matched.csv',rows)

if __name__=='__main__':main()
