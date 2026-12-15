"""Disjoint-pair agreement of initial update directions; no test data."""
import itertools
from pathlib import Path
import numpy as np
from verify import read, save, sha

src=Path('horizon/expand/episodes.csv')
out=Path('horizon/replica_signal')
splits=[((0,j),tuple(i for i in (1,2,3) if i!=j)) for j in (1,2,3)]


def vector(r):
    p=Path(r['file'])
    assert sha(p)==r['sha256']
    with np.load(p,allow_pickle=False) as x:
        ix=x['idx']
        z=x['logits'][ix].reshape(-1,256).astype('d')
        ids=x['ids'][ix].reshape(-1).astype(int)-31744
        h=x['hidden'].reshape(-1,4096).astype('d')
        assert int(x['post'][-1].all())==int(r['ok']) and int(x['rep'])==int(r['rep'])
    prob=np.exp(z-z.max(1,keepdims=True))
    score=-prob/prob.sum(1,keepdims=True)
    score[np.arange(len(ids)),ids]+=1
    assert abs(score.sum(1)).max()<1e-10
    return (score.T@h/len(ids)).ravel()


def compare(K,y,method):
    values=[]
    for a,b in splits:
        weights=[]
        for pair in (a,b):
            sel=list(pair);w=np.zeros(4);z=y[sel]
            if method=='grpo':w[sel]=z-z.mean()
            elif z.sum():w[sel]=z/z.sum()
            weights.append(w)
        G=np.array(weights)@K@np.array(weights).T
        if G[0,0]*G[1,1]>0:
            values.append(G[0,1]/np.sqrt(G[0,0]*G[1,1]))
    return values


def main():
    assert sha(src)=='c16b1d7b5bbc901da54eb67d0e230ebfcdb7afa4b2eec3cc0eb57d631e403794'
    rows=read(src);table=[];cross=[]
    for task in range(4):
        groups={}
        for j in range(4):
            s=97100+100*task+j
            part=[r for r in rows if int(r['seed'])==s]
            assert [int(r['rep']) for r in part]==list(range(4)) and len({r['initial'] for r in part})==1
            V=np.stack([vector(r) for r in part]);K=V@V.T
            y=np.array([int(r['ok']) for r in part],float)
            for method in ('grpo','sft'):
                vals=compare(K,y,method)
                null=[v for perm in sorted(set(itertools.permutations(y))) for v in compare(K,np.array(perm),method)]
                if method=='grpo':
                    assert len(vals)==2*int(y.sum()==2)
                    if null:assert abs(np.mean(null))<1e-12
                    w=y-y.mean()
                else:w=y
                if w.any():
                    g=w@V
                    groups[method,s]=g/np.linalg.norm(g)
                table.append(dict(task=task,seed=s,method=method,successes=int(y.sum()),valid=len(vals),
                                  zero_pair_splits=3-len(vals),cosine=np.mean(vals) if vals else '',
                                  label_null=np.mean(null) if null else '',positive=sum(v>0 for v in vals)))
        for method in ('grpo','sft'):
            keys=[s for m,s in groups if m==method]
            for a,b in itertools.combinations(keys,2):
                cross.append(dict(task=task,method=method,a=a,b=b,cosine=groups[method,a]@groups[method,b]))
    out.mkdir(exist_ok=True)
    for name,items in [('layouts',table),('cross',cross)]:
        path=out/(name+'.csv')
        if path.exists():assert read(path)==[{k:str(v) for k,v in r.items()} for r in items]
        else:save(path,items)
    for m in ('grpo','sft'):
        sub=[r for r in table if r['method']==m and r['valid']]
        other=[r['cosine'] for r in cross if r['method']==m]
        print(m,'eligible layouts',len(sub),'mean',np.mean([r['cosine'] for r in sub]),
              'null',np.mean([r['label_null'] for r in sub]),'cross full-group pairs',len(other),np.mean(other))


if __name__=='__main__':main()
