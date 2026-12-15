from sample import point,env,load,image,teacher,Native,frame
from optimize import sign_agree,lp
from pathlib import Path
import numpy as np,csv
root=Path('pcsd/segment');raw=root/'raw'
def save(name,rows):
    with (root/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def score(pi,e,file):
    with np.load(file) as x:
        s=int(x['seed']);k=int(x['task']);ph=int(x['phase']);target=int(x['target']);b=point(s,ph)
        assert b['target']==target
        y=x['y'][x['step']==0].reshape(3,2).mean(1)
        pics=[];ids=[];old=[]
        for j in [0,2,4]:
            with np.load(raw/f'r{s}_{j}.npz') as r:
                o,sig=load(e,b);assert sig==str(r['sig'])
                for t in range(16):
                    p=image(o);pics.append(p);ids.append(r['ids'][t]);old.append(r['logits'][t])
                    if t%4==0:np.testing.assert_array_equal(p,r['rgb'][t//4])
                    o,*_=e.step(r['actions'][t].tolist());np.testing.assert_allclose(frame(e),r['post'][t],atol=1e-8,rtol=0)
        ids=np.stack(ids);p,n=teacher(pi,k,target,pics,ids)
        np.savez(raw/f'dense{s}.npz',pos=p,neg=n,ids=ids,q=y)
        chosen=lambda z:np.take_along_axis(lp(z),(ids-31744)[...,None],-1)[...,0].reshape(3,16,7)
        pos,neg,base=map(chosen,[p,n,np.stack(old)]);d=pos-neg
        scores=dict(pos=pos.sum((1,2)),neg=neg.sum((1,2)),base=base.sum((1,2)),contrast=d.sum((1,2)),xyz=d[:,:,:3].sum((1,2)),rot=d[:,:,3:6].sum((1,2)),grip=d[:,:,6].sum(1),sparse=d[:,::4].sum((1,2)),first=d[:,0].sum(1))
        row=dict(seed=s,task=k,phase=ph,pairs=int(np.triu(y[:,None]!=y,1).sum()),**{a:sign_agree(v,y) for a,v in scores.items()})
        return row,[dict(seed=s,candidate=j,q=y[j],**{a:v[j] for a,v in scores.items()}) for j in range(3)]
if __name__=='__main__':
    pi=Native();rows=[];values=[]
    for k in range(2):
        e=env(k)
        try:
            for f in sorted(raw.glob(f't{912+k}*.npz')):
                row,v=score(pi,e,f);print(row);rows.append(row);values.extend(v)
        finally:e.close()
    assert len(rows)==8
    save('dense.csv',rows);save('dense_values.csv',values)
