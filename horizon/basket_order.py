"""Check overlap of physical goal order across five completed exploration panels."""
from pathlib import Path
import os
import numpy as np
from verify import read,sha,save

panels={
    'rep':'695946ee20069e86e40a6f947b17f129eae281bbdab22f6c072f882f2a1de36b',
    'curve':'2b76977258b85b8df2e4cae9ae9cc8f340accc2feaedc5064a89d4f700630490',
    'transfer':'ed7be0e64875e6c92fe1d859c142b07bdecc6edae0ec195bd2128c357287ebf0',
    'balance':'f135c69001f62a51521721be12b5265e4a2b187a644c74ee0747ff3f7c7a4c99',
    'eight':'f5c89267f2593f64080cb8efaa7d106a290cfc08cd77f355a61f71d882598f8a'}
root=Path('horizon');folder=root/'basket_order'


def order(post):
    assert post.ndim==2 and post.shape[1]==2 and np.isin(post,[0,1]).all()
    hit=np.flatnonzero(post.any(1));one=post.sum(1)==1
    first=int(hit[0]) if len(hit) else -1
    lead='none' if first<0 else 'both' if not one[first] else str(int(post[first].argmax()))
    return dict(lead=lead,t=first+1 if first>=0 else -1,
                remaining0=int((one & (post[:,1]==1)).sum()),remaining1=int((one & (post[:,0]==1)).sum()))


def run():
    assert order(np.array([[0,0],[0,1],[0,0],[1,0],[1,1]]))==dict(lead='1',t=2,remaining0=1,remaining1=1)
    assert order(np.zeros((1,2)))['lead']=='none' and order(np.ones((1,2)))['lead']=='both'
    rows=[];summary=[];layouts=set()
    for name,stamp in panels.items():
        src=root/name/'episodes.csv';assert sha(src)==stamp
        for r in read(src):
            s=int(r['seed']);a=r['arm'];k=int(r['task'])
            f=src.parent/'test'/f'{s}_{a}.npz';assert sha(f)==r['sha256']
            with np.load(f,allow_pickle=False) as x:
                pre=x['pre'][:,-2:];post=x['post'][:,-2:];assert not pre[0].any()
                np.testing.assert_array_equal(pre[1:],post[:-1]);assert len(post)==int(r['n'])
                m=order(post);assert m['t']==int(r['first']) and int(post[-1].all())==int(r['ok'])
                if a=='base':assert r['layout'] not in layouts;layouts.add(r['layout'])
                rows.append(dict(panel=name,task=k,seed=s,arm=a,ok=int(r['ok']),**m))
    assert len(rows)==630 and len(layouts)==66
    for k in (0,1,2):
        for label in ('base','adapted'):
            sub=[r for r in rows if r['task']==k and (r['arm']=='base')==(label=='base')]
            assert len({r['seed'] for r in sub})==22
            counts={}
            for code in ('0','1','none','both'):
                ids=[r for r in sub if r['lead']==code]
                counts['first_'+code]=len(ids);counts['ok_'+code]=sum(r['ok'] for r in ids)
            summary.append(dict(task=k,group=label,episodes=len(sub),layouts=22,**counts,
                ever_remaining0=sum(r['remaining0']>0 for r in sub),
                layouts_remaining0=len({r['seed'] for r in sub if r['remaining0']>0})))
            print(summary[-1])
    pairs=[]
    for r in rows:
        if r['lead']!='1':continue
        same=[p for p in rows if p['seed']==r['seed'] and p['lead']=='0']
        assert all(p['task']==r['task'] and p['panel']==r['panel'] for p in same)
        gaps=[abs(p['t']-r['t']) for p in same]
        pairs.append(dict(**r,budget=520-r['t'],available=len(same),gap=min(gaps) if gaps else '',
                          **{f'within_{t}':sum(g<=t for g in gaps) for t in (10,25,50,100)}))
    assert len(pairs)==12 and len({r['seed'] for r in pairs})==6
    for t in (10,25,50,100):
        eligible=[r for r in pairs if r[f'within_{t}']]
        print('within',t,'episodes',len(eligible),'layouts',len({r['seed'] for r in eligible}))
    folder.mkdir(exist_ok=True)
    for name,data in [('episodes',rows),('summary',summary),('timing',pairs)]:
        path=folder/(name+'.csv')
        if path.exists():assert read(path)==[{k:str(v) for k,v in r.items()} for r in data]
        else:save(path,data)
        print(name,len(data),sha(path))


if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
    run()
