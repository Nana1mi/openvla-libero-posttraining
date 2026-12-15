"""Historical control: same disjoint rollout sets, dense vs fixed sparse caches."""
import itertools
from pathlib import Path
import numpy as np
from verify import read,save,sha


def features(r):
    f=Path('native/traces')/f"base_{r['seed']}_{r['rep']}.npz"
    assert sha(f)==r['sha256'] and r['arm']=='base'
    with np.load(f,allow_pickle=False) as x:
        h=x['hidden'].astype('d');z=x['logits'].astype('d');ids=x['ids'].astype(int)-31744
        assert int(x['success'])==int(r['ok']) and len(ids)==int(r['n'])
    p=np.exp(z-z.max(-1,keepdims=True));score=-p/p.sum(-1,keepdims=True)
    score[np.arange(len(ids))[:,None],np.arange(7),ids]+=1
    return np.stack([(score[::d].reshape(-1,256).T@h[::d].reshape(-1,4096)).ravel()/(7*len(h[::d])) for d in (1,8)])


def split(y,m,n):
    for a in itertools.combinations(range(8),n):
        for b in itertools.combinations([i for i in range(8) if i not in a],n):
            if b<a:continue
            W=np.zeros((2,8))
            for j,part in enumerate([list(a),list(b)]):
                z=y[part];W[j,part]=z if m=='sft' else z-z.mean()
            yield W


def main():
    source=Path('native/base_episodes.csv')
    assert sha(source)=='adc5b4a94ce8e26d1386aceb5eb27b715310d7966fcc9b00ff4846349d0fec06'
    data=read(source);out=[]
    for s in range(83200,83204):
        rows=[r for r in data if int(r['seed'])==s]
        assert [int(r['rep']) for r in rows]==list(range(8)) and len({r['initial'] for r in rows})==1
        y=np.array([int(r['ok']) for r in rows],float)
        V=np.stack([features(r) for r in rows]).transpose(1,0,2)
        K=V@V.transpose(0,2,1)
        for m in ('grpo','sft'):
            for n in (2,4):
                Ws=list(split(y,m,n));assert len(Ws)==(210 if n==2 else 35)
                scores=[]
                for w in Ws:
                    if not w.any(1).all():continue
                    g=w@K@w.T
                    scores.append(g[:,0,1]/np.sqrt(g[:,0,0]*g[:,1,1]))
                dense,sparse=np.mean(scores,0) if scores else ('','')
                out.append(dict(seed=s,method=m,members=n,successes=int(y.sum()),splits=len(Ws),valid=len(scores),dense=dense,sparse=sparse))
    target=Path('horizon/replica_signal/dense.csv');assert not target.exists()
    save(target,out)
    for m in ('grpo','sft'):
        for n in (2,4):
            sub=[r for r in out if r['method']==m and r['members']==n and r['valid']]
            print(m,n,'layouts',len(sub),'dense and sparse',np.mean([[r['dense'],r['sparse']] for r in sub],0))


if __name__=='__main__':main()
