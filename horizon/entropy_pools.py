"""Frozen complete trajectories, paired within layout. All actions, not stride-8."""
import os,math
from pathlib import Path
import numpy as np
from verify import read,sha
from pairing_fit import fixed
from direction_check import avg
from draw_check import commands

root=Path('horizon')
pools=['expand','breadth']
windows={'full':slice(None),'first150':slice(150),'101to150':slice(100,150),'first200':slice(200)}
metrics=['tokens','motion','grip','binary']

def main():
    episodes=[];pairs=[];summary=[];seen=set()
    for pool,n,digest in zip(pools,[64,128],['c16b1d7b5bbc901da54eb67d0e230ebfcdb7afa4b2eec3cc0eb57d631e403794','83fe6081568159a180bc19989bec7544da16bd7ad356ec4ad1d41b85c610c5a2']):
        src=root/pool/'episodes.csv';assert sha(src)==digest
        rows=read(src);assert len(rows)==n
        for r in rows:
            p=Path(r['file']);assert sha(p)==r['sha256'] and int(r['n'])>=200
            if r['rep']=='0':
                assert r['initial'] not in seen
                seen.add(r['initial']);ident=r['initial']
            assert ident==r['initial']
            with np.load(p,allow_pickle=False) as x:
                assert str(x['initial'])==ident and int(x['reward'][-1]>0)==int(r['ok'])
                commands(x['ids'],x['actions'])
                z=x['logits'].astype(float);z-=z.max(-1,keepdims=True)
                lp=z-np.log(np.exp(z).sum(-1,keepdims=True));prob=np.exp(lp)
                H=-(prob*lp).sum(-1)
                assert H.shape==(int(r['n']),7) and abs(H-x['stats'][:,:,1]).max()<1e-5
                b=np.stack([prob[:,6,:65].sum(-1),prob[:,6,65:].sum(-1)])
                assert abs(b.sum(0)-1).max()<1e-12
                binary=-(b*np.log(b)).sum(0)
                assert (binary<=H[:,6]+1e-12).all()
                for window,s in windows.items():
                    episodes.append(dict(pool=pool,seed=r['seed'],rep=r['rep'],task=int(r['task']),ok=int(r['ok']),window=window,
                        n=len(H[s]),tokens=H[s].mean(),motion=H[s,:6].mean(),grip=H[s,6].mean(),binary=binary[s].mean()))
        for seed in sorted({e['seed'] for e in rows}):
            for window in windows:
                sub=[e for e in episodes if e['seed']==seed and e['window']==window]
                assert [e['rep'] for e in sub]==list('0123')
                for m in metrics:
                    success=[e[m] for e in sub if e['ok']];fail=[e[m] for e in sub if not e['ok']]
                    if not success or not fail:continue
                    auc=avg([int(x>y)+.5*int(x==y) for x in fail for y in success])
                    pairs.append(dict(pool=pool,seed=seed,task=sub[0]['task'],window=window,metric=m,n_ok=len(success),
                                      success=avg(success),failure=avg(fail),gap=avg(fail)-avg(success),auc=auc))
    for pool in pools+['both']:
        for k in [-1,0,1,2,3]:
            for win in windows:
                for m in metrics:
                    group=[r for r in pairs if (pool=='both' or pool==r['pool']) and (k==-1 or k==r['task']) and r['window']==win and r['metric']==m]
                    if not group:continue
                    n=len(group);pos=sum(r['gap']>0 for r in group);neg=sum(r['gap']<0 for r in group);n0=pos+neg
                    sign_p=min(1,2*sum(math.comb(n0,i) for i in range(min(pos,neg)+1))/2**n0)
                    summary.append(dict(pool=pool,task=k,window=win,metric=m,n=n,positive=pos,negative=neg,sign_p=sign_p,
                                        **{f:avg([r[f] for r in group]) for f in ['success','failure','gap','auc']}))
    assert len(seen)==48 and len(pairs)==35*len(windows)*len(metrics)
    dest=root/'entropy_pools';dest.mkdir(exist_ok=True)
    for name,items in [('episodes',episodes),('layouts',pairs),('summary',summary)]:
        path=dest/(name+'.csv');fixed(path,items);print(name,len(items),sha(path))
    for r in summary:
        if r['pool']=='both' and r['task']==-1 and r['window'] in ('full','first150'):print(r)

if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
    main()
