"""Independent descriptive audit of the teacher on the student's own action prefixes."""
import os,sys,math
from pathlib import Path
import numpy as np,torch
from original_teacher import read,sha,fixed,pool,root as tr
from original_fit import root as fit
assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
torch.set_num_threads(2)
out=Path('horizon/original_evidence');out.mkdir(exist_ok=True)
def compute():
    routes=read(tr/'routes.csv');cache=read(tr/'cache.csv');params=read(fit/'updates.csv')
    assert len(routes)==32 and len(params)==5
    files=[tr/'routes.csv',tr/'cache.csv',fit/'updates.csv',Path('horizon/original_diagnostics.py')]
    fixed(out/'sources.csv',[dict(path=str(f),sha256=sha(f)) for f in files])
    f=next(a for a in params if a['arm']=='srpo')
    assert sha(Path(f['path']))==f['sha256']
    state=torch.load(f['path'],map_location='cpu',weights_only=True);assert state['step']==10
    agg=[];per=[];cells=[]
    for r in routes:
        n=int(r['n']);s=r['seed'];j=r['rep'];y=int(r['ok'])
        if r['sdpo']!='1':continue
        assert not y and r['available']=='1'
        c,=[a for a in cache if a['seed']==s and a['rep']==j]
        assert sha(Path(c['file']))==c['sha256']
        with np.load(pool/'raw'/f'{s}_{j}.npz',allow_pickle=False) as a,np.load(c['file'],allow_pickle=False) as b:
            assert np.array_equal(a['imagesha'],b['hashes']) and np.array_equal(a['ids'],b['ids'])
            ix=torch.from_numpy(a['ids'].astype(np.int64)-31744).reshape(-1,1)
            lp=torch.from_numpy(a['logits']).reshape(-1,256).double().log_softmax(-1)
            lq=torch.from_numpy(b['z']).reshape(-1,256).double().log_softmax(-1)
            pp=lp.exp();qq=lq.exp();h=-(qq*lq).sum(-1)
            hh=-(pp*lp).sum(-1)
            lm=torch.logaddexp(lp,lq)-math.log(2)
            dist=.5*(pp*(lp-lm)+qq*(lq-lm)).sum(1)
            diff=(lq-lp).gather(1,ix).flatten()
            flip=(lp.argmax(1)!=lq.argmax(1)).double()
            mean_full=(torch.from_numpy(b['z']).view(-1,256).float()+torch.from_numpy(b['h']).reshape(-1,4096).float()@state['ema'].T).double().log_softmax(-1)
            hfinal=-(mean_full.exp()*mean_full).sum(-1)
            for a0 in [96,256]:
                cells.append(dict(seed=s,rep=j,t=a0,H=float(h.reshape(n,7)[a0].mean()),raw_weight=float((-h.reshape(n,7)[a0]).exp().mean()),
                    JS256=float(dist.reshape(n,7)[a0].mean())))
            vals=torch.stack([h,hh,dist,diff,flip,hfinal],dim=-1).numpy().reshape(n,7,-1)
            per.append(dict(seed=s,rep=j,n=n,meanH=h.mean().item(),meanJS=dist.mean().item(),weight0=(-h).exp().mean().item()))
            agg.append((int(r['task']),vals))
    assert agg
    full=np.concatenate([v for _,v in agg]);norm=np.exp(-full[:,:,0]).mean()
    assert abs(float(read(fit/'srpo_trace.csv')[0]['H'])-full[:,:,0].mean())<1e-5
    result=[]
    for group in ('all','0','1','2','3'):
        z=[v for k,v in agg if group in ('all',str(k))]
        if not z:continue
        z=np.concatenate(z)
        for axis in ['all']+list(range(7)):
            a=z.reshape(-1,6) if axis=='all' else z[:,axis,:]
            w=np.exp(-a[:,0])/norm
            result.append(dict(group=group,axis=axis,n=len(a),teacher_H=a[:,0].mean(),student_H=a[:,1].mean(),mean_weight=w.mean(),
                mass=w.sum()/full[:,:,0].size,JS256=a[:,2].mean(),weighted_JS256=np.average(a[:,2],weights=w),
                teacher_minus_student_logged_lp=a[:,3].mean(),argmax_change=a[:,4].mean(),ema_end_H=a[:,5].mean()))
    fixed(out/'teacher_stats.csv',result);fixed(out/'failure.csv',per);fixed(out/'candidate_states.csv',cells)
    print('verified independent teacher statistics',len(per),len(full),result[0])
def compare():
    t=Path('horizon/original_correction')
    p=read(t/'pairs.csv');cells=read(out/'candidate_states.csv')
    x=[];y=[]
    for r in p:
        b,=[a for a in cells if all(a[k]==r[k] for k in ('seed','rep','t'))]
        x.append(dict(**r,**b))
    fixed(out/'correction_join.csv',x)
    for s in ['all']+sorted({r['seed'] for r in x}):
        a=[r for r in x if s in ('all',r['seed'])]
        w=np.array([float(r['raw_weight']) for r in a])
        for k in ('ok','target','end','retained'):
            v=np.array([int(r[k]) for r in a])
            y.append(dict(seed=s,metric=k,n=len(v),changed=sum(int(r['changed']) for r in a),wins=int((v>0).sum()),
                          losses=int((v<0).sum()),ties=int((v==0).sum()),mean=v.mean(),weighted=np.average(v,weights=w)))
    fixed(out/'correction_summary.csv',y)
    print('verified correction association',len(x))
if __name__=='__main__':
    if sys.argv[1:]==['--fit']:compute()
    elif sys.argv[1:]==['--correction']:compare()
    else:raise ValueError(sys.argv)
