"""Post-fit distribution drift on the original state and token prefix, no extra training."""
import os,torch,sys,itertools,numpy as np
from pathlib import Path
from original_pool import fixed,read,sha,root as pool
from original_fit import arms,root as fit
assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
torch.set_num_threads(2)
out=Path('horizon/original_evidence');w={};per=[];pairs=[];rr=read(fit/'updates.csv')
for r in rr:
    p=Path(r['path']);assert sha(p)==r['sha256']
    w[r['arm']]=torch.load(p,map_location='cpu',weights_only=True)['delta']
for r in read(pool/'episodes.csv'):
    p=Path(r['file']);assert sha(p)==r['sha256']
    with np.load(p,allow_pickle=False) as x:
        h=torch.from_numpy(x['hidden']).view(-1,4096).float();z=torch.from_numpy(x['logits']).view(-1,256).float()
        ids=torch.from_numpy(x['ids'].astype(np.int64)-31744).view(-1,1)
        base=z.double().log_softmax(-1)
        b=base.exp();v={'base':base};gold=base.gather(1,ids)
        row=dict(task=r['task'],seed=r['seed'],rep=r['rep'],ok=r['ok'],tokens=len(h))
        for a in ['base']+arms:
            if a!='base':v[a]=(z+h@w[a].T).double().log_softmax(-1)
            q=v[a];term=(b*(base-q)).sum(1)
            per.append(dict(**row,arm=a,kl=term.mean().item(),nll=-q.gather(1,ids).mean().item(),
                shift=(q.gather(1,ids)-gold).mean().item(),flip=(q.argmax(1)!=base.argmax(1)).double().mean().item()))
        for a in ['grpo','route','sdpo']:
            p,q=v[a],v['srpo']
            pairs.append(dict(**row,contrast='srpo-'+a,kl=(p.exp()*(p-q)).sum(1).mean().item(),tv=.5*(p.exp()-q.exp()).abs().sum(1).mean().item(),
                flip=(p.argmax(1)!=q.argmax(1)).double().mean().item()))
    if len(per)%48==0:print('checked',len(per)//6,flush=True)
def aggregate(a,field):
    return sum(x[field]*x['tokens'] for x in a)/sum(x['tokens'] for x in a)
summary=[];gaps=[]
for g in ['all','success','failure']:
    for name in ['base']+arms:
        a=[x for x in per if x['arm']==name and (g=='all' or (g=='success')==bool(int(x['ok'])))]
        summary.append(dict(group=g,arm=name,tokens=sum(x['tokens'] for x in a),**{k:aggregate(a,k) for k in ('kl','nll','shift','flip')}))
        if g=='all' and name!='base':
            assert abs(summary[-1]['kl']-float(next(r['kl'] for r in rr if r['arm']==name)))<1.e-6
    for name in ['grpo','route','sdpo']:
        a=[x for x in pairs if x['contrast']=='srpo-'+name and (g=='all' or (g=='success')==bool(int(x['ok'])))]
        gaps.append(dict(group=g,contrast='srpo-'+name,tokens=sum(x['tokens'] for x in a),**{k:aggregate(a,k) for k in ('kl','tv','flip')}))
for name,rows in [('drift_by_trajectory',per),('paired_drift',pairs),('drift',summary),('paired_summary',gaps)]:fixed(out/(name+'.csv'),rows)
print('verified drift',len(per),len(pairs))
