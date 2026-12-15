"""Separate frozen-only historical sample; exclude all current isolate_eval episodes."""
import numpy as np,os
from temporal_probe import order
from verify import read,sha,save
from pathlib import Path
from collections import Counter
root=Path('horizon')
prior={r['seed'] for r in read(root/'temporal_probe/rows.csv')}
rows=[];seen=set()
for job in ['branch','breadth_eval','sign_eval','clause_eval','retest_eval','persist_eval']:
    d=root/job
    for r in read(d/'episodes.csv'):
        if r['arm']!='base' or r['task'] not in ('2','3'):continue
        assert r['seed'] not in prior and r['initial'] not in seen
        seen.add(r['initial'])
        f=d/'test'/(r['seed']+'_base.npz');assert sha(f)==r['sha256']
        with np.load(f,allow_pickle=False) as x:
            pre=x['pre'];p=x['post'][:,-2:];c=x['contact']
            assert not pre[0,-2:].any() and np.array_equal(pre[1:,-2:],p[:-1])
            assert c.shape==p.shape and int(r['ok'])==int(p[-1].all())
            z=pre[:,3:9].reshape(-1,2,3)
            dist=np.linalg.norm(z-z[:1],axis=2)
            rows.append(dict(pool=job,task=r['task'],seed=r['seed'],first=order(p,1),contact=order(c,1),
                        move2cm=order(dist>.02,1),move5cm=order(dist>.05,1),ok=r['ok'],sha256=r['sha256']))
out=root/'temporal_probe/frozen_validation.csv'
if out.exists():assert read(out)==rows
else:save(out,rows)
print(len(rows),sha(out))
for k in ['2','3']:
    a=[r for r in rows if r['task']==k]
    print(k,len(a),Counter((r['first'],r['contact'],r['move5cm'],r['ok']) for r in a))
