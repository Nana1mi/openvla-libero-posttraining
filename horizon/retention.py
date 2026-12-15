"""Check what the trained heads preserve on fixed prefixes, not new rollouts."""
from pathlib import Path
import numpy as np
import torch
from coverage_probe import load,sets
from balance import load as load_heads,arms
from verify import read,save,sha

dst=Path('horizon/retention')

def summarize(diff,w):
    assert diff.ndim==3 and len(w)==len(diff) and abs(w.sum()-1)<1e-10
    assert diff.sum(-1).abs().max()<1e-10
    weighted=diff*w[:,None,None]
    marginal=.5*weighted.sum(0).abs().sum(-1)
    conditional=.5*weighted.abs().sum((0,2))
    assert (marginal<=conditional+1e-12).all()
    return marginal,conditional

def check():
    d=torch.tensor([[[.25,-.25]],[[-.25,.25]]],dtype=torch.float64)
    w=torch.tensor([.5,.5],dtype=torch.float64)
    m,c=summarize(d,w);assert m.item()==0 and c.item()==.25
    m,c=summarize(d[[0,0]],w);assert m.item()==c.item()==.25
    m,c=summarize(d,torch.tensor([.25,.75],dtype=torch.float64));assert m.item()==.125 and c.item()==.25

def datasets():
    path=Path('horizon/complement/selection.csv')
    assert sha(path)=='35a4afe3972aace6d0f87e5c1e1b2ca029f197a5f5e76f7fd382925900946759'
    sel={int(r['seed']):r for r in read(path)};assert len(sel)==8
    groups={'A':[],'B':[],'probe':[]};seen=set();scope=[]
    for pool in sets:
        for s,k,keys,x in load(pool):
            if pool[0]=='fit':
                seen.update(keys);r=sel[s];j=int(r['rep']);ix=x['rep']==j
                assert ix.sum()==int(r['frames']) and x['y'][ix].bool().all()
                tag='A' if int(r['order'])<=4 else 'B'
            else:
                assert s not in sel and seen.isdisjoint(keys)
                ix=x['rep']>=0;tag='probe'
            with np.load(pool[1]/'raw'/f't{s}.npz') as raw:
                g=raw['pre'][ix.numpy(),-2:];t=int(raw['target'])
                assert np.isin(g,[0,1]).all() and not g.all(1).any()
                scope.append(dict(pool=tag,task=k,seed=s,frames=len(g),both_pending=int((g.sum(1)==0).sum()),
                                  prompted_done=int(g[:,t].sum()),only_prompted_pending=int(g[:,1-t].sum())))
            d={name:x[name][ix] for name in ('rep','h','z','pos')}
            groups[tag].append((s,d))
    save(dst/'scope.csv',scope)
    assert [sum(len(v['rep']) for _,v in group) for group in groups.values()]==[78,74,1135]
    return groups

@torch.no_grad()
def main():
    check();dst.mkdir(exist_ok=True);weights=dict(zip(arms,load_heads()))
    offset=Path('horizon/marginal/offsets.npz');assert sha(offset)=='f0c1d24dad41905e7e1676274391c4305eb8ee3e9711422a5a4a44e171b156bf'
    with np.load(offset) as f:bias={k:torch.tensor(f[k]) for k in f.files}
    rows=[];layouts=[];details=[];leave=[]
    for tag,group in datasets().items():
        layout=[];mass=[]
        for seed,d in group:
            r=d['rep'].numpy();count=np.bincount(r)
            layout.extend([seed]*len(r));mass.extend(1/(count[r]*len(np.unique(r))*len(group)))
        w=torch.tensor(mass,dtype=torch.float64);assert abs(w.sum()-1)<1e-10
        z,h,q=[torch.cat([d[k] for _,d in group]) for k in ('z','h','pos')]
        p=z.double().log_softmax(-1);q=q.double().log_softmax(-1)
        def score(arm,lp):
            diff=lp.exp()-p.exp();m,c=summarize(diff,w)
            gain=(q.exp()*(lp-p)).sum(-1);drift=(p.exp()*(p-lp)).sum(-1)
            assert drift.min()>-1e-10
            avg=lambda a:float((w*a.mean(-1)).sum())
            row=dict(pool=tag,arm=arm,layouts=len(group),frames=len(w),marginal_tv=float(m.mean()),
                     conditional_tv=float(c.mean()),fraction=float(m.sum()/c.sum()),
                     old_kl=avg(drift),teacher_gain=avg(gain))
            rows.append(row)
            for j in range(7):
                details.append(dict(pool=tag,arm=arm,dimension=j,marginal_tv=float(m[j]),conditional_tv=float(c[j]),
                                    gain=float((gain[:,j]*w).sum())))
            for s,_ in group:
                ix=np.array(layout)==s;local=w[ix]*len(group);lm,lc=summarize(diff[ix],local)
                layouts.append(dict(pool=tag,arm=arm,seed=s,marginal_tv=float(lm.mean()),conditional_tv=float(lc.mean()),
                                    gain=float((gain[ix].mean(-1)*local).sum())))
                if tag=='probe' and arm.endswith(('_balanced','_scaled','_full')):
                    mass_left=w[~ix]/w[~ix].sum();mm,mc=summarize(diff[~ix],mass_left)
                    leave.append(dict(removed=s,arm=arm,marginal_tv=float(mm.mean()),conditional_tv=float(mc.mean()),
                                      gain=float((gain[~ix].mean(-1)*mass_left).sum())))
            return row
        if tag!='probe':
            target=score('target',(q+bias[tag+'_balanced']).log_softmax(-1))
            assert target['marginal_tv']<1e-7
        for arm,head in weights.items():
            if arm=='base':continue
            row=score(arm,(z.double()+(h.float()@head.T).double()).log_softmax(-1))
            if arm.endswith(('_balanced','_scaled','_full')):print(row,flush=True)
    save(dst/'summary.csv',rows);save(dst/'layouts.csv',layouts);save(dst/'dimensions.csv',details)
    assert len(leave)==48
    save(dst/'leave_one.csv',leave);contrasts=[]
    for g in ('A','B'):
        for ref in ('full','scaled'):
            for key in ('gain','marginal_tv','conditional_tv'):
                def delta(rows,index,field):
                    def by(arm):return {r[index]:r[field] for r in rows if r['arm']==g+'_'+arm}
                    a,b=by('balanced'),by(ref);assert len(a)==8 and a.keys()==b.keys()
                    return np.array([a[s]-b[s] for s in sorted(a)])
                removal=delta(leave,'removed',key)
                point=delta([r for r in layouts if r['pool']=='probe'],'seed',key)
                field='teacher_gain' if key=='gain' else key
                pool={r['arm']:r[field] for r in rows if r['pool']=='probe'}
                total=pool[g+'_balanced']-pool[g+'_'+ref]
                if key!='marginal_tv':
                    np.testing.assert_allclose(removal,(8*total-point)/7,atol=1e-12,rtol=0)
                record=dict(split=g,reference=ref,metric=key,delta=total,positive_layouts=int((point>0).sum()),
                            loo_min=removal.min(),loo_max=removal.max(),loo_positive=int((removal>0).sum()))
                contrasts.append(record);print(record)
    save(dst/'sensitivity.csv',contrasts)

if __name__=='__main__':main()
