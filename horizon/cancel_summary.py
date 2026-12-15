"""Recount all V arms and the historical availability of opening controls."""
import os,numpy as np
from pathlib import Path
from verify import read,save,sha
assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
d=Path('horizon/cancel')
assert sha(d/'rows.csv')=='d406a7892a9219318eee42a4131e68f8d7ba925d1599789ef29bee98e3c992e0'
r=read(d/'rows.csv');assert r[:15]==read(d/'rows_15.csv')
v=[];s=[]
for a in r:
    if a['arm']!='continue':continue
    f=d/(a['seed']+'_continue.npz');assert sha(f)==a['sha256']
    with np.load(f,allow_pickle=False) as z:b=z['seq']
    before=b[:np.argmax(b[:,0])] if b[:,0].any() else b
    assert len(before)>0
    v.append(dict(seed=a['seed'],task=a['task'],raw=a['sha256'],steps=len(before),
       open_first=int(b[0,1]),reopened=int(any(np.diff(before[:,1].astype(int))>0))))
for k in ('all','0','1'):
    for arm in ['continue','pause','lift']:
        rows=[a for a in r if k in ('all',a['task']) and a['arm']==arm and a['reason']=='trigger']
        s.append(dict(task=k,arm=arm,n=len(rows),**{f:sum(int(i[f]) for i in rows) for f in ('kept','never','restore','both','closed','end_in')},
           gap=sum(i['never']=='1' and i['restore']=='0' for i in rows),orig_steps=sum(int(i['recorded']) for i in rows)))
assert len(v)==38 and all(r['open_first'] and not r['reopened'] for r in v)
for f,rows in [('opening.csv',v),('summary.csv',s)]:
    if (d/f).exists():assert read(d/f)==[{k:str(v) for k,v in x.items()} for x in rows]
    else:save(d/f,rows)
    print(f,len(rows),sha(d/f))
