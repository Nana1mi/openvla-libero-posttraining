"""Reconstruct the pairing interventions and evaluate full-group out-of-fold slopes."""
import os
from pathlib import Path
import numpy as np
import torch
from pairing_fit import root,prev,all_arms,new,read,sha,fixed
from held_direction import score
from direction_check import cov


def labels():
    for row in read(root/'source.csv'):assert sha(Path(row['path']))==row['sha256']
    rows=read(root/'labels.csv');assert len(rows)==64
    design=read(Path('horizon/breadth/design.csv'))
    for f in (0,1):
        sub=[r for r in rows if int(r['fold'])==f];assert len(sub)==32
        assert abs(sum(float(r['rms'])**2-float(r['d4'])**2 for r in sub))<1e-10
        for r in sub:
            d,=[p for p in design if int(p['seed'])==int(r['seed'])+9000 and r['rep']==p['rep']]
            assert r['task']==d['task'] and r['wide']==d['wide'] and r['fold']==d['deep']
            peers=[p for p in sub if p['seed']==r['seed'] and p['rep']!=r['rep']];assert len(peers)==3
            same,=[p for p in peers if p['wide']==r['wide']]
            diffs=[(int(r['ok'])-int(p['ok']))/(1+2e-8) for p in peers]
            np.testing.assert_allclose(sorted(float(r[a]) for a in all_arms[:3]),sorted(diffs),atol=1e-12,rtol=0)
            assert abs(float(r['d2'])-(int(r['ok'])-int(same['ok']))/(1+2e-8))<1e-12
            assert abs(float(r['mean'])-np.mean(diffs))<1e-12
            assert abs(float(r['rms'])-float(r['factor'])*float(r['mean']))<1e-12
            p=(int(r['ok'])+sum(int(x['ok']) for x in peers))/4
            assert abs(float(r['d4'])-(int(r['ok'])-p)/((p*(1-p))**.5+1e-8))<1e-12
    return {(r['seed'],r['rep']):r for r in rows}


def weights():
    index=read(root/'updates.csv');assert [r['name'] for r in index]==[f'{a}_{f}' for f in (0,1) for a in new]
    index.extend(r for r in read(prev/'updates.csv') if r['name'].split('_')[0] in ('d2','d4'))
    heads={}
    for r in index:
        name=r['name'];path=Path(r['path']);a,f=name.split('_');folder=root if a in new else prev
        trace=folder/name/'grpo_trace.csv';assert sha(path)==r['sha256'] and sha(trace)==r['trace']
        assert [int(x['step']) for x in read(trace)]==list(range(65)) and int(r['steps'])==64
        w=torch.load(path,map_location='cpu',weights_only=True)
        assert w.dtype==torch.float32 and w.shape==(256,4096) and torch.isfinite(w).all()
        recorded=float(r['norm']);actual=float(w.norm());promoted=float(w.double().norm())
        print('norm errors',name,actual-recorded,promoted-recorded)
        assert abs(actual-recorded)<1e-6
        assert abs(promoted-float(w.double().square().sum().sqrt()))<1e-11
        heads[a,f]=w.double()
    assert len(heads)==12
    torch.testing.assert_close(heads['rms','0'],heads['d4','0'],rtol=0,atol=0)
    print('exact first-fold control: RMS and D4 heads match')
    return heads,index


@torch.no_grad()
def audit():
    meta=labels();heads,index=weights();episodes=read(Path('horizon/expand/episodes.csv'));scores=[]
    assert len(episodes)==len(meta)==64
    for e in episodes:
        r=meta[e['seed'],e['rep']];assert all(e[k]==r[k] for k in ('task','ok','frames'))
        path=Path(e['file']);assert sha(path)==e['sha256']
        with np.load(path,allow_pickle=False) as x:
            ix=x['idx'];z=torch.from_numpy(x['logits'][ix]).double();h=torch.from_numpy(x['hidden']).double()
            ids=torch.from_numpy(x['ids'][ix]).long()-31744;old=z.log_softmax(-1)
        for (a,f),w in heads.items():
            q=(z+h@w.T).log_softmax(-1);kl=float((old.exp()*(old-q)).sum(-1).mean())
            g,v,_=score(z,ids,h,w)
            scores.append(dict(arm=a,fold=f,seed=r['seed'],rep=r['rep'],task=int(r['task']),ok=int(r['ok']),
                               selected=int(r['fold']==f),kl=kl,score=g,fisher=v))
    for r in index:
        a,f=r['name'].split('_');train=[v for v in scores if v['arm']==a and v['fold']==f and v['selected']]
        assert len(train)==32 and 0<float(r['kl'])<=.006001
        assert abs(np.mean([v['kl'] for v in train])-float(r['kl']))<1e-6
    layouts=[];stats=[];ref=read(Path('horizon/held_direction/rehearsal/sensitivity.csv'))
    for a in all_arms:
        held=[r for r in scores if not r['selected'] and r['arm']==a];assert len(held)==64
        for s in sorted({r['seed'] for r in held}):
            group=[r for r in held if r['seed']==s];assert len(group)==4 and len({r['fold'] for r in group})==1
            layouts.append(dict(arm=a,fold=group[0]['fold'],task=group[0]['task'],seed=s,slope=cov(group),
                                fisher=np.mean([r['fisher'] for r in group]),kl=np.mean([r['kl'] for r in group])))
        for k in (-1,0,1,2,3):
            data=[r for r in layouts if r['arm']==a and (k==-1 or r['task']==k)]
            def metric(rows):return np.mean([r['slope'] for r in rows])/np.sqrt(np.mean([r['fisher'] for r in rows]))
            val=metric(data);loo=[metric([r for r in data if r['seed']!=p['seed']]) for p in data]
            if a in ('d2','d4'):
                row,=[r for r in ref if r['selected']=='0' and r['arm']==a and int(r['task'])==k and r['metric']=='all_pairs']
                assert abs(val-float(row['normalized']))<1e-10
            result=dict(arm=a,task=k,normalized=val,minimum=min(loo),maximum=max(loo),
                        positive=sum(r['slope']>0 for r in data),negative=sum(r['slope']<0 for r in data),
                        held_kl=np.mean([r['kl'] for r in data]),fold0=metric([r for r in data if r['fold']=='0']),
                        fold1=metric([r for r in data if r['fold']=='1']))
            stats.append(result)
            if k==-1:print(result,flush=True)
    for name,rows in [('scores',scores),('layouts',layouts),('stats',stats)]:
        path=root/(name+'.csv');fixed(path,rows);print(name,len(rows),sha(path))


if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1' and torch.get_num_threads()<=2
    audit()
