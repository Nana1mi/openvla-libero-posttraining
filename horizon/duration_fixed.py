"""Fixed old heads on new layouts. Old out-of-fold task sensitivity is a separate panel."""
import os,sys
from pathlib import Path
import numpy as np
import torch
from duration_check import weights,score,arms,effect,root,sha,read,fixed,avg,cov


def summaries(data):
    result=[]
    for k in [-1,0,1,2,3]:
        for kind in (['all'] if k==-1 else ['only','omit']):
            rows=[r for r in data if kind=='all' or (r['task']==k)==(kind=='only')]
            val=effect(rows)
            assert abs(val['mass_effect']+val['allocation_effect']-val['net'])<1e-12
            result.append(dict(task=k,split=kind,layouts=len(rows)//4,**val))
    return result


@torch.no_grad()
def main(check):
    heads,_=weights();old=root.parent/'expand/episodes.csv'
    assert sha(root/'updates.csv')=='a05a5ba28d533c38ebcdf58776ad63c07d673b06d3a636ba3a55bbc9fa75ff33'
    assert sha(root/'scores.csv')=='4a045c9f84e5ff5e3c819cc9a137c8dc45f296775bd02a4ba6fd81011f7996b1'
    source=old if check else root.parent/'breadth/episodes.csv'
    ref=root/'scores.csv' if check else root.parent/'pairing/fixed/scores.csv'
    base={(r['seed'],r['rep'],r['fold'],r['arm']):r for r in read(ref)}
    episodes=read(source);n=4 if check else 8;first=97100 if check else 106100
    assert [(int(r['task']),int(r['seed']),int(r['rep'])) for r in episodes]==[(k,first+100*k+j,i) for k in range(4) for j in range(n) for i in range(4)]
    if not check:
        assert len(read(source.parent/'audit.csv'))==16
        for k in ('initial','seed'):assert {r[k] for r in episodes}.isdisjoint(r[k] for r in read(old))
    rows=[];data=[];checks=0
    for e in episodes:
        s=e['seed'];j=e['rep'];p=source.parent/'raw'/f'{s}_{j}.npz'
        assert e['file']==str(p) and sha(p)==e['sha256']
        with np.load(p,allow_pickle=False) as x:
            np.testing.assert_array_equal(x['idx'],np.arange(0,len(x['reward']),8))
            assert str(x['initial'])==e['initial'] and int(x['ok'])==int(e['ok'])==int(x['reward'][-1]>0)
            h=torch.from_numpy(x['hidden']);z=torch.from_numpy(x['logits'][::8]);ids=torch.from_numpy(x['ids'][::8]).long()-31744
        for (a,f),w in heads.items():
            g,v,_=score(z,ids,h,w)
            if check or a=='episode':
                r=base[s,j,str(f),a if check else 'd4'];checks+=1
                assert r['ok']==e['ok'] and abs(float(r['score'])-g)<1e-10 and abs(float(r['fisher'])-v)<1e-10
                if check and int(r['selected']):continue
            rows.append(dict(arm=a,fold=f,seed=s,rep=j,task=int(e['task']),ok=int(e['ok']),score=g,fisher=v))
    assert checks==(512 if check else 256)
    for a in arms:
        for s in sorted({r['seed'] for r in rows}):
            group=[r for r in rows if r['arm']==a and r['seed']==s]
            fold=sorted({r['fold'] for r in group});assert len(fold)==(1 if check else 2)
            assert all([r['rep'] for r in group if r['fold']==f]==list('0123') for f in fold)
            data.append(dict(arm=a,task=group[0]['task'],seed=s,slope=avg([cov([r for r in group if r['fold']==f]) for f in fold]),
                             fisher=avg([r['fisher'] for r in group])))
    stats=summaries(data)
    if check:
        for r in stats:
            if r['split']=='omit':print(r);continue
            refrow,=[t for t in read(root/'stats.csv') if int(t['task'])==r['task']]
            for field in (*arms,'net','mass_effect','allocation_effect','interaction'):assert abs(r[field]-float(refrow[field]))<1e-10
        fixed(root/'task_drop.csv',stats);print('verified old scores',checks,sha(root/'task_drop.csv'));return
    dest=root/'fixed';dest.mkdir(exist_ok=True)
    files=[source,ref,root/'updates.csv',Path(__file__),root.parent/'duration_check.py']
    for name,items in [('source',[dict(path=str(p),sha256=sha(p)) for p in files]),('scores',rows),('layouts',data),('stats',stats)]:
        path=dest/(name+'.csv');fixed(path,items);print(name,len(items),sha(path))
    print(stats[0])


if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1' and torch.get_num_threads()<=2
    assert sys.argv[1:] in (['--check'],['--new']);main(sys.argv[1]=='--check')
