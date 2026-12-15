"""Paired truncation decomposition. Success length is hindsight only."""
import os
from itertools import product
import numpy as np
from verify import sha,read
from entropy_pools import root,pools,avg,fixed
from pathlib import Path
dest=root/'entropy_pools'

def main():
    base=dest/'episodes.csv'
    assert sha(base)=='425639fb9b61899376517e9e58f117ff3da4a0327b6ce81e1ca3cea4ed4e8fdc'
    ref={(r['seed'],r['rep']):r for r in read(base) if r['window']=='full'}
    check={(r['seed'],r['metric']):r for r in read(dest/'layouts.csv') if r['window']=='full'}
    pairs=[];layouts=[];stats=[]
    for pool in pools:
        es=read(root/pool/'episodes.csv')
        for seed in sorted({e['seed'] for e in es}):
            group=[r for r in es if r['seed']==seed];assert len({r['initial'] for r in group})==1
            if len({r['ok'] for r in group})!=2:continue
            traces={}
            for e in group:
                p=Path(e['file']);assert sha(p)==e['sha256']
                with np.load(p,allow_pickle=False) as x:
                    z=x['logits'].astype(float);z-=z.max(-1,keepdims=True)
                    prob=np.exp(z);prob/=prob.sum(-1,keepdims=True)
                    g=np.stack([prob[:,6,:65].sum(-1),prob[:,6,65:].sum(-1)])
                    v=dict(tokens=-(prob*np.log(prob)).sum(-1).mean(1),binary=-(g*np.log(g)).sum(0))
                    for m in v:assert abs(v[m].mean()-float(ref[seed,e['rep']][m]))<1e-10
                    traces[e['rep']]=v
            for metric in ['binary','tokens']:
                meta=dict(pool=pool,task=int(group[0]['task']),seed=seed,metric=metric)
                records=[]
                for s,f in product(*[[e['rep'] for e in group if e['ok']==y] for y in '10']):
                    a,b=traces[s][metric],traces[f][metric];t=len(a)
                    assert len(b)==520 and 200<=t<=520
                    full=b.mean()-a.mean();shared=b[:t].mean()-a.mean()
                    tail=(b[t:].sum()-(520-t)*b[:t].mean())/520
                    assert abs(shared+tail-full)<1e-11
                    records.append(dict(**meta,success=s,failure=f,t=t,full=full,shared=shared,extra=tail,
                        auc_equal=int(shared>0)+.5*int(shared==0),auc_full=int(full>0)+.5*int(full==0)))
                pairs.extend(records)
                d={k:avg([r[k] for r in records]) for k in ('t','full','shared','extra','auc_equal','auc_full')}
                assert abs(d['full']-float(check[seed,metric]['gap']))<1e-10
                layouts.append(dict(**meta,pairs=len(records),**d))
    assert len(layouts)==70
    for pool in pools+['both']:
        for task in [-1,0,1,2,3]:
            for m in ['binary','tokens']:
                group=[r for r in layouts if r['metric']==m and (pool=='both' or pool==r['pool']) and (task==-1 or task==r['task'])]
                if not group:continue
                means={k:avg([r[k] for r in group]) for k in ('t','full','shared','extra','auc_equal','auc_full')}
                stats.append(dict(pool=pool,task=task,metric=m,n=len(group),pairs=sum(r['pairs'] for r in group),
                     positive_shared=sum(r['shared']>0 for r in group),positive_extra=sum(r['extra']>0 for r in group),**means))
    for name,items in [('tail_pairs',pairs),('tail_layouts',layouts),('tail_summary',stats)]:
        path=dest/(name+'.csv');fixed(path,items);print(name,len(items),sha(path))
    for r in stats:
        if r['task']==-1 or (r['pool']=='both' and r['metric']=='binary'):print(r)

if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
    main()
