"""Replay and held-layout audit. This cannot establish a return improvement."""
from pathlib import Path
import numpy as np
import torch
from verify import read,save,sha
from prefix_guard import arms,fit,root,source
from path_support import histories,per_step

def weights():
    table=read(root/'updates.csv');assert tuple(r['arm'] for r in table)==arms
    index=Path('horizon/eight/weights.csv');assert sha(index)=='fe1faa03a53c970a33ee789474451495af07f6f4cf799602f632c168f60c3501'
    heads={}
    for r in table:
        for k in ('prefix_guard','prefix_paths','path_support'):assert sha(Path('horizon')/(k+'.py'))==r[k]
        assert int(r['updates'])==64 and int(r['extra_frames'])==612
        trace=read(root/(r['arm']+'_trace.csv'));assert [int(x['step']) for x in trace]==list(range(65))
        assert float(trace[0]['replay'])==0
    for r in table+[r for r in read(index) if r['arm'] in ('orig_fwd','orig_scaled')]:
        p=Path(r['path']);assert sha(p)==r['sha256'];w=torch.load(p,map_location='cpu',weights_only=True)
        assert w.shape==(256,4096) and torch.isfinite(w).all();heads[r['arm']]=w
    assert len(heads)==6
    h,p,t,m=source();data=[]
    for name,w in heads.items():
        lp=p.double().log_softmax(-1);q=t.double().log_softmax(-1);cur=(lp+h.double()@w.double().T).log_softmax(-1)
        gain=float(m.double()@((q.exp()*(cur-lp)).sum(-1).mean(1)))
        trust=float(m.double()@((lp.exp()*(lp-cur)).sum(-1).mean(1)))
        if name in arms:
            row=next(r for r in table if r['arm']==name)
            assert abs(trust-float(row['train_kl']))<1e-6 and abs(gain-float(row['teacher_gain']))<1e-6
        assert 0<trust<=.006001;data.append(dict(arm=name,train_kl=trust,teacher_gain=gain,norm=float(w.norm())))
    save(root/'source_audit.csv',data);return heads

@torch.no_grad()
def audit():
    heads=weights();rows=[];summary=[]
    for s,i,h,p,ids,stop,hit,y in histories():
        pool='replay' if (s,i) in fit else 'same' if s%2==0 else 'held'
        for arm,w in heads.items():
            q=(p+(h@w.T).double()).log_softmax(-1);lr,k,_=per_step(p,q,ids)
            cum=lr.sum(1).cumsum(0);end=float(cum[-1]);worst=max(0.,-float(cum.min()))
            assert worst>=max(0.,-end)-1e-9
            rows.append(dict(arm=arm,pool=pool,seed=s,rep=i,y=y,n=len(h),full_kl=float(k.sum()),
                             reach_kl=float(k[:stop].sum()),worst=worst,end=end,end_hinge=max(0.,-end),
                             hidden_drop=worst-max(0.,-end),overlap=np.exp(min(0.,end))))
    assert len(rows)==192
    for pool,n in [('replay',2),('same',14),('held',16)]:
        for arm in heads:
            part=[r for r in rows if r['pool']==pool and r['arm']==arm];assert len(part)==n
            for s in ['all']+sorted({r['seed'] for r in part}):
                use=[r for r in part if s=='all' or s==r['seed']]
                record=dict(pool=pool,arm=arm,layout=s,n=len(use),
                    **{key:np.mean([r[key] for r in use]) for key in ('full_kl','reach_kl','worst','end','end_hinge','hidden_drop','overlap')})
                summary.append(record)
                if s=='all':print(pool,arm,*(round(record[k],5) for k in ('full_kl','worst','end_hinge','overlap')))
    # The closed-loop evaluator owns summary.csv.
    for path,records in [(root/'traces.csv',rows),(root/'replay_summary.csv',summary)]:
        if path.exists():
            assert read(path)==[{k:str(v) for k,v in row.items()} for row in records],path
        else:save(path,records)

if __name__=='__main__':audit()
