"""Test the marginal effect of including failures, with fixed old-policy prefixes."""
from pathlib import Path
import hashlib
import numpy as np
import torch
from verify import read,save,sha

out=Path('horizon/rep')
sets=[('fit',Path('pcsd/segment'),'3e5ff9737c313faa54e5069a49bb6ca846868d637bd9a01f5e7244abc42d66f8'),
      ('probe',Path('pcsd'),'0088c56d9466a04781bed96198a993a13fe3076d5ca49a029cbcebf2f3c5626e')]

def digest(rgb,ids):
    return hashlib.sha256(rgb.tobytes()+ids[:6].tobytes()).digest()

def load(pool):
    tag,folder,checksum=pool
    assert sha(folder/'manifest.csv')==checksum
    paths={r['file']:r['sha256'] for r in read(folder/'manifest.csv')}
    files=sorted((folder/'raw').glob('t*.npz'));assert len(files)==8
    for path in files:
        assert sha(path)==paths[str(path)]
        with np.load(path) as x:
            s=int(x['seed']);k=int(x['task']);keys=[]
            for j in range(6):
                p=folder/'raw'/f'r{s}_{j}.npz';assert sha(p)==paths[str(p)]
                mask=x['rep']==j
                with np.load(p) as r:
                    assert (x['y'][mask]==int(r['ok'])).all()
                    np.testing.assert_array_equal(x['step'][mask],r['idx'])
                    np.testing.assert_array_equal(x['ids'][mask],r['ids'][r['idx']])
                    assert len(r['rgb'])==mask.sum()
                    keys.extend(digest(rgb,ids) for rgb,ids in zip(r['rgb'],x['ids'][mask]))
            assert (x['rep'][1:]>=x['rep'][:-1]).all()
            yield s,k,keys,{key:torch.as_tensor(x[key]) for key in ('rep','y','h','z','pos','ids','step')}

def kl(a,b):return (a.exp()*(a-b)).sum(-1).mean(1)

@torch.no_grad()
def run():
    weights={};details=[];summary=[];seen=set();trained=set()
    for r in read(out/'weights.csv'):
        p=Path(r['path']);assert sha(p)==r['sha256']
        weights[r['arm']]=torch.load(p,map_location='cpu',weights_only=True)
    for name in ('soft_success','route','sft','grpo'):
        a,b=weights['opsd'],weights[name]
        print('opsd vs',name,'cosine',float((a*b).sum()/(a.norm()*b.norm())),'difference norm',float((a-b).norm()))
    for pool in sets:
        tag=pool[0]
        for s,k,keys,d in load(pool):
            assert s not in seen;seen.add(s)
            if tag=='fit':trained.update(keys)
            else:assert trained.isdisjoint(keys)
            success=d['y'].bool();good={key for key,y in zip(keys,success) if y}
            duplicate=torch.as_tensor([key in good for key in keys])
            h=d['h'].float();z=d['z'].double();q=d['pos'].double().log_softmax(-1)
            base=z.log_softmax(-1);A,B=[(z+(h@weights[a].T).double()).log_softmax(-1) for a in ('opsd','soft_success')]
            ids=(d['ids'].long()-31744)[...,None]
            metrics=dict(old_all=kl(base,A),old_success=kl(base,B),success_all=kl(B,A),
                         tv=.5*(A.exp()-B.exp()).abs().sum(-1).mean(1),
                         mode_change=(A.argmax(-1)!=B.argmax(-1)).double().mean(1),
                         teacher_gain=kl(B,q)-kl(A,q),recorded_logp=(A-B).gather(-1,ids).squeeze(-1).mean(1))
            for part,mask in [('success',success),('failure',~success),('overlap',~success&duplicate),
                              ('distinct',~success&~duplicate),('late_fail',~success&(d['step']>=16))]:
                for j in range(6):
                    use=mask&(d['rep']==j)
                    if not use.any():continue
                    details.append(dict(pool=tag,task=k,seed=s,rep=j,part=part,frames=int(use.sum()),
                                        **{m:float(v[use].mean()) for m,v in metrics.items()}))
        for part in ('success','failure','overlap','distinct','late_fail'):
            rows=[r for r in details if r['pool']==tag and r['part']==part]
            if not rows:continue
            seeds=sorted({r['seed'] for r in rows})
            avg=lambda m:np.mean([np.mean([r[m] for r in rows if r['seed']==s]) for s in seeds])
            summary.append(dict(pool=tag,part=part,layouts=len(seeds),continuations=len(rows),frames=sum(r['frames'] for r in rows),
                                **{m:avg(m) for m in metrics}))
            print(tag,part,len(seeds),len(rows),summary[-1]['frames'],*(round(avg(m),7) for m in metrics))
    save(out/'coverage_detail.csv',details);save(out/'coverage.csv',summary)

if __name__=='__main__':run()
