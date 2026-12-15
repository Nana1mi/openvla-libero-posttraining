"""Old paired updates on four draws of each new layout. Never select a matching."""
from pathlib import Path
import os,sys
import numpy as np
import torch
from pairing_check import weights,score,cov,root,read,sha,fixed,all_arms


def aggregate(rows):
    arm_scores={}
    for a in all_arms:
        g=[r for r in rows if r['arm']==a];assert len(g)>0
        arm_scores[a]=float(np.mean([r['slope'] for r in g])/np.sqrt(np.mean([r['fisher'] for r in g])))
    v=arm_scores['d4'];p=[arm_scores[a] for a in all_arms[:3]]
    return dict(**arm_scores,vs_average=v-sum(p)/3,vs_max=v-max(p),vs_min=v-min(p),
                vs_mean_objective=v-arm_scores['mean'],vs_rms=v-arm_scores['rms'])


@torch.no_grad()
def main(check):
    heads,_=weights();assert sha(root/'updates.csv')=='64cb0a30da098e09821fb7a691455d08b4d5b6dea4220a7ee1851a0538cc3212'
    old=root.parent/'expand/episodes.csv';source=old if check else root.parent/'breadth/episodes.csv'
    assert sha(old)=='c16b1d7b5bbc901da54eb67d0e230ebfcdb7afa4b2eec3cc0eb57d631e403794'
    episodes=read(source);n=4 if check else 8;first=97100 if check else 106100
    assert [(int(r['task']),int(r['seed']),int(r['rep'])) for r in episodes]==[(k,first+100*k+j,i) for k in range(4) for j in range(n) for i in range(4)]
    if not check:
        assert len(read(source.parent/'audit.csv'))==16
        for key in ('seed','initial'):assert {r[key] for r in episodes}.isdisjoint(r[key] for r in read(old))
    assert len({r['initial'] for r in episodes})==4*n
    control=root/'scores.csv' if check else root.parent/'held_direction/fixed/scores.csv'
    if check:assert sha(control)=='1b40914eea588fe1641f7c7790a2931a2d6ee73b60637ebee91b33bf33da5102'
    refs={(r['seed'],r['rep'],r['arm'],r['fold']):r for r in read(control)}
    rows=[];data=[];stats=[];count=0
    for e in episodes:
        s=e['seed'];j=e['rep'];path=source.parent/'raw'/f'{s}_{j}.npz'
        assert str(path)==e['file'] and sha(path)==e['sha256']
        with np.load(path,allow_pickle=False) as x:
            ix=x['idx'];np.testing.assert_array_equal(ix,np.arange(0,len(x['reward']),8))
            assert int(x['ok'])==int(e['ok'])==int(x['reward'][-1]>0) and str(x['initial'])==e['initial']
            z=torch.from_numpy(x['logits'][ix]);ids=torch.from_numpy(x['ids'][ix]).long()-31744;h=torch.from_numpy(x['hidden'])
        for (a,f),w in heads.items():
            g,v,_=score(z,ids,h,w)
            if check or a in ('d2','d4'):
                ref=refs[s,j,a,f];count+=1
                assert abs(g-float(ref['score']))<1e-10 and abs(v-float(ref['fisher']))<1e-10
            rows.append(dict(arm=a,fold=f,seed=s,task=int(e['task']),rep=j,ok=int(e['ok']),score=g,fisher=v))
    assert count==(768 if check else 512)
    for a in all_arms:
        for s in sorted({r['seed'] for r in rows}):
            group=[r for r in rows if r['arm']==a and r['seed']==s];assert len(group)==8
            slopes=[cov([r for r in group if r['fold']==f]) for f in ('0','1')]
            data.append(dict(arm=a,seed=s,task=group[0]['task'],slope=sum(slopes)/2,fisher=np.mean([r['fisher'] for r in group])))
    for k in (-1,0,1,2,3):
        sub=[r for r in data if k==-1 or r['task']==k];seeds=sorted({r['seed'] for r in sub})
        assert len(seeds)==(4*n if k==-1 else n)
        val=aggregate(sub);drops=[aggregate([r for r in sub if r['seed']!=s])['vs_average'] for s in seeds]
        stats.append(dict(task=k,layouts=len(seeds),**val,min_drop=min(drops),max_drop=max(drops)))
    if check:
        print('reproduced',count,'episode scores and verified 5 contrasts; no held-out claim');return
    dest=root/'fixed';dest.mkdir(exist_ok=True)
    files=[source,control,root/'updates.csv',Path(__file__),root.parent/'pairing_check.py']
    for name,items in [('source',[dict(path=str(p),sha256=sha(p)) for p in files]),('scores',rows),('layouts',data),('stats',stats)]:
        path=dest/(name+'.csv');fixed(path,items);print(name,len(items),sha(path))
    print(stats[0])


if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1' and torch.get_num_threads()<=2
    assert sys.argv[1:] in (['--check'],['--new']);main(sys.argv[1]=='--check')
