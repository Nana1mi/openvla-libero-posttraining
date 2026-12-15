"""Evaluate a fixed panel of old updates on all four draws of unseen layouts."""
import os,sys,math
from pathlib import Path
import numpy as np
import torch
from held_direction import score,arms,root,read,save,sha
from direction_check import cov,avg


def heads():
    path=root/'breadth_heads/rehearsal/updates.csv'
    assert sha(path)=='462082f206b9893f6519f92c848f2bd8d623cd6772aadd92bc12671242290d6c'
    panel={}
    for r in read(path):
        f=Path(r['path']);assert sha(f)==r['sha256']
        panel[r['name']]=torch.load(f,weights_only=True,map_location='cpu').double()
    assert list(panel)==[a+'_'+str(i) for a in arms for i in range(2)]
    return panel


def summary(scores):
    layout=[];stats=[];paired=[]
    for a in arms:
        sub=[r for r in scores if r['arm']==a]
        for s in sorted({r['seed'] for r in sub}):
            rows=[r for r in sub if r['seed']==s];assert len(rows)==8
            groups=[[r for r in rows if r['fold']==i] for i in range(2)]
            assert all([r['rep'] for r in g]==list(range(4)) for g in groups)
            assert [r['ok'] for r in groups[0]]==[r['ok'] for r in groups[1]]
            f0,f1=map(cov,groups)
            layout.append(dict(seed=s,arm=a,task=rows[0]['task'],slope=(f0+f1)/2,fold0=f0,fold1=f1,
                               fisher=avg([r['fisher'] for r in rows])))
        for k in [-1,0,1,2,3]:
            items=[r for r in layout if r['arm']==a and (k==-1 or r['task']==k)]
            def estimate(records):
                return avg([r['slope'] for r in records])/math.sqrt(avg([r['fisher'] for r in records]))
            drop=[estimate([r for r in items if r['seed']!=q['seed']]) for q in items]
            stats.append(dict(arm=a,task=k,layouts=len(items),normalized=estimate(items),
                              drop_min=min(drop),drop_max=max(drop),
                              **{f:avg([r[f] for r in items]) for f in ('slope','fold0','fold1','fisher')}))
    for b in ('d2','ds','w2','ws'):
        for k in [-1,0,1,2,3]:
            def entries(a):return {r['seed']:r for r in layout if r['arm']==a and (k==-1 or r['task']==k)}
            x,y=entries('d4'),entries(b);assert x.keys()==y.keys()
            def diff(omit=None):
                vals=[]
                for panel in (x,y):
                    items=[v for s,v in panel.items() if s!=omit]
                    vals.append(avg([r['slope'] for r in items])/math.sqrt(avg([r['fisher'] for r in items])))
                return vals[0]-vals[1]
            drops=[diff(s) for s in x]
            paired.append(dict(task=k,arm='d4',reference=b,normalized_diff=diff(),drop_min=min(drops),drop_max=max(drops)))
    return layout,stats,paired


def main(check):
    panel=heads();old=root/'expand/episodes.csv';assert sha(old)=='c16b1d7b5bbc901da54eb67d0e230ebfcdb7afa4b2eec3cc0eb57d631e403794'
    pool=root/('expand' if check else 'breadth');source=pool/'episodes.csv';episodes=read(source)
    if not check:
        assert len(read(pool/'audit.csv'))==16
        for key in ('seed','initial'):assert {r[key] for r in episodes}.isdisjoint(r[key] for r in read(old))
    n=4 if check else 8;start=97100 if check else 106100
    assert [(int(r['task']),int(r['seed']),int(r['rep'])) for r in episodes]==[(k,start+k*100+j,i) for k in range(4) for j in range(n) for i in range(4)]
    assert len({r['initial'] for r in episodes})==4*n
    scores=[]
    for e in episodes:
        seed=int(e['seed']);j=int(e['rep']);path=pool/'raw'/f'{seed}_{j}.npz'
        assert path==Path(e['file']) and sha(path)==e['sha256']
        with np.load(path,allow_pickle=False) as data:
            ix=np.arange(0,len(data['reward']),8);np.testing.assert_array_equal(ix,data['idx'])
            assert str(data['initial'])==e['initial'] and int(data['reward'][-1]>0)==int(e['ok'])
            if j==0:initial=e['initial']
            assert initial==e['initial']
            z=torch.from_numpy(data['logits'][ix]);ids=torch.from_numpy(data['ids'][ix]).long()-31744
            h=torch.from_numpy(data['hidden'])
        for name,w in panel.items():
            a,f=name.split('_');g,v,_=score(z,ids,h,w)
            scores.append(dict(arm=a,fold=int(f),task=int(e['task']),seed=seed,rep=j,score=g,fisher=v,ok=int(e['ok'])))
    layout,stats,paired=summary(scores)
    if check:
        path=root/'held_direction/rehearsal/scores.csv'
        assert sha(path)=='9642bebe7f7eaf4765edeaf174007188d4f7d0b1156ba6b2c12619ead3a2c4e7'
        for r,q in zip(scores,read(path),strict=True):assert all(str(v)==q[k] for k,v in r.items())
        for a in ('d2','d4','ds'):
            for r in [x for x in layout if x['arm']==a]:
                points=[float(t['all_pairs']) for t in read(path.parent/'layout.csv') if t['arm']==a and int(t['seed'])==r['seed']]
                assert len(points)==2 and abs(r['slope']-avg(points))<1e-10
        print('passed 640 score reproductions and 48 complete-layout contrasts; not a held-out estimate');return
    dest=root/'held_direction/fixed';dest.mkdir(exist_ok=True)
    files=[Path(__file__),root/'held_direction.py',root/'direction_check.py',source,old,root/'breadth_heads/rehearsal/updates.csv']
    for name,items in [('source',[dict(path=str(f),sha256=sha(f)) for f in files]),('scores',scores),('layout',layout),('stats',stats),('paired',paired)]:
        p=dest/(name+'.csv')
        if p.exists():assert read(p)==[{k:str(v) for k,v in r.items()} for r in items]
        else:save(p,items)
        print(name,len(items),sha(p))


if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1' and torch.get_num_threads()<=2
    assert sys.argv[1:] in (['--check'],['--new']);main(sys.argv[1]=='--check')
