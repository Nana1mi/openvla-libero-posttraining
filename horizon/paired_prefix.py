"""Exact shared histories from unfiltered, independently sampled training rollouts."""
import itertools
from pathlib import Path
import numpy as np
from verify import read, save, sha

pool=Path('horizon/expand/episodes.csv')
history=Path('native/base_episodes.csv')
root=Path('horizon/paired_prefix')


def load(r, historical):
    s,j=int(r['seed']),int(r['rep'])
    p=Path('native/traces')/f'base_{s}_{j}.npz' if historical else Path(r['file'])
    assert sha(p)==r['sha256']
    with np.load(p,allow_pickle=False) as x:
        a={k:x[k] for k in ('states','ids','logits','actions')}
        if not historical:a['grip']=x['grip']
        if 'imagesha' in x.files:a['pics']=x['imagesha']
        else:a['pics']=x['rgb']
    assert len(a['pics'])==len(a['ids'])==int(r['n'])
    assert a['ids'].shape==(len(a['ids']),7) and a['logits'].shape==(len(a['ids']),7,256)
    return a


def soft(x):
    a=np.exp(x.astype('d')-x.max())
    return a/a.sum()


def compare(x,y):
    n=min(len(x['ids']),len(y['ids']))
    diff=np.argwhere(x['ids'][:n]!=y['ids'][:n])
    if not len(diff):return dict(t=n,d=-1,dist=-1,left=-1,right=-1,rank_gap=-1,command_delta=0.,tv='',grip_tv='',single_change=0,other_tv='')
    t,d=map(int,diff[0])
    assert ('grip' in x)==('grip' in y)
    for key in (['states','pics','grip'] if 'grip' in x else ['states','pics']):
        np.testing.assert_array_equal(x[key][:t+1],y[key][:t+1])
    np.testing.assert_array_equal(x['logits'][:t],y['logits'][:t])
    np.testing.assert_array_equal(x['logits'][t,:d+1],y['logits'][t,:d+1])
    l,r=int(x['ids'][t,d])-31744,int(y['ids'][t,d])-31744
    rank=np.argsort(np.argsort(-x['logits'][t,d].astype('d'),kind='stable'))
    gap=abs(int(rank[l])-int(rank[r]));assert gap>0
    command=abs(float(x['actions'][t,d])-float(y['actions'][t,d]))
    tv=grip=other='';single=0
    if d<6:
        p,q=soft(x['logits'][t,d+1]),soft(y['logits'][t,d+1])
        tv=float(.5*abs(p-q).sum())
        single=int(np.array_equal(x['ids'][t,d+1:6],y['ids'][t,d+1:6]))
        if single:
            p,q=soft(x['logits'][t,6]),soft(y['logits'][t,6])
            grip=abs(float(p[:65].sum()-q[:65].sum()))
        other=float(np.mean([.5*abs(soft(x['logits'][t,k])-soft(y['logits'][t,k])).sum() for k in range(d+1,7)]))
    return dict(t=t,d=d,dist=abs(l-r),left=l,right=r,rank_gap=gap,command_delta=command,tv=tv,grip_tv=grip,single_change=single,other_tv=other)


def main():
    assert sha(pool)=='c16b1d7b5bbc901da54eb67d0e230ebfcdb7afa4b2eec3cc0eb57d631e403794'
    assert sha(history)=='adc5b4a94ce8e26d1386aceb5eb27b715310d7966fcc9b00ff4846349d0fec06'
    rows=[];summary=[]
    for tag,source,seeds,reps in [('expand',pool,[97100+k*100+j for k in range(4) for j in range(4)],4),('history',history,list(range(83200,83204)),8)]:
        records=read(source)
        for s in seeds:
            sub=[r for r in records if int(r['seed'])==s]
            assert [int(r['rep']) for r in sub]==list(range(reps)) and len({r['initial'] for r in sub})==1
            batch=[load(r,tag=='history') for r in sub]
            for i,j in itertools.combinations(range(reps),2):
                rows.append(dict(pool=tag,seed=s,first=i,second=j,grip_recorded=int('grip' in batch[i]),**compare(batch[i],batch[j])))
            del batch
        data=[r for r in rows if r['pool']==tag]
        for group in ('all','adjacent','rank','both','nonadjacent'):
            part=[r for r in data if 0<=r['d']<6 and dict(all=True,adjacent=r['dist']==1,rank=r['rank_gap']==1,
                    both=r['dist']==r['rank_gap']==1,nonadjacent=r['dist']>1)[group]]
            direct=[r for r in part if r['single_change']]
            eligible=sorted({r['seed'] for r in part})
            by=[np.mean([r['tv'] for r in part if r['seed']==s]) for s in eligible]
            row=dict(pool=tag,group=group,all_pairs=len(data),motions=len(part),layouts=len(eligible),
                     next_tv_equal_layout=np.mean(by) if by else '',next_tv_pair=np.mean([r['tv'] for r in part]) if part else '',
                     max_next=max([r['tv'] for r in part],default=''),isolated_for_grip=len(direct),
                     grip_tv_pair=np.mean([r['grip_tv'] for r in direct]) if direct else '')
            summary.append(row);print(tag,group,len(part),len(eligible),row['next_tv_equal_layout'],row['max_next'],len(direct))
    root.mkdir(exist_ok=True)
    for name,table in [('pairs',rows),('summary',summary)]:
        path=root/(name+'.csv')
        if path.exists():assert read(path)==[{k:str(v) for k,v in r.items()} for r in table]
        else:save(path,table)


if __name__=='__main__':main()
