"""Full-trajectory group controls, kitchen tasks only. No GPU access or evaluation."""
from pathlib import Path
import sys,time
import numpy as np
import torch
from verify import read,save,sha
from full_groups import prepare,full_episode
from risk_set import profile,group,tests

arms=('sft','grpo','loo_length','loo','clock','clock_back','age_back','age')
pool=Path('horizon/expand')
root=Path('horizon/risk_train')

def historical():
    index=Path('native/base_episodes.csv');assert sha(index)=='adc5b4a94ce8e26d1386aceb5eb27b715310d7966fcc9b00ff4846349d0fec06'
    rows=[dict(r,task=0,file=f"native/traces/base_{r['seed']}_{r['rep']}.npz") for r in read(index)
          if int(r['seed']) in (83200,83202) and int(r['rep'])<4]
    def load(row,k,s,j):
        with np.load(row['file']) as x:
            return dict(h=x['hidden'][::8],z=x['logits'][::8],ids=x['ids'][::8],step=np.arange(0,len(x['ids']),8),pre=x['pre'][::8,-2:])
    return rows,load

def build(rows,loader):
    rows=sorted(rows,key=lambda r:(int(r['task']),int(r['seed']),int(r['rep'])))
    for r in rows:assert sha(Path(r['file']))==r['sha256']
    b,_=prepare(rows,4,loader);records=[];details=[];groups=[]
    for i,r in enumerate(rows):
        ix=b['traj']==i
        with np.load(r['file']) as x:
            pre=x['pre'][:,-2:];ix8=np.arange(0,len(pre),8)
            np.testing.assert_array_equal(b['step'][ix],ix8);np.testing.assert_array_equal(b['pre'][ix],pre[ix8])
            np.testing.assert_array_equal(b['ids'][ix],x['ids'][ix8])
            assert int(r['ok'])==int(x['post'][-1,-2:].all())
            records.append(profile(pre,int(r['ok'])))
    for m in arms[3:]:b[m]=np.zeros_like(b['w'])
    for start in range(0,len(rows),4):
        ids=list(range(start,start+4));assert len({rows[i]['seed'] for i in ids})==1
        sub=group(records,ids);seed=int(rows[start]['seed']);outcomes=[records[i]['y'] for i in ids]
        info=dict(task=int(rows[start]['task']),seed=seed,successes=sum(outcomes),mixed=int(min(outcomes)!=max(outcomes)))
        for i in ids:
            ix=b['traj']==i;y=records[i]['y'];bases,support=sub[i]
            for m in arms[3:]:b[m][ix]=y-bases[m][::8]
            np.testing.assert_allclose(b['loo'][ix],(y-np.mean(outcomes))*4/3,atol=1e-12)
            details.append(dict(seed=seed,rep=i-start,y=y,n=len(records[i]['phase']),frames=int(ix.sum()),
                                **{m+'_empty':int((support[m][::8]==0).sum()) for m in ('clock','age')},
                                **{m+'_sum':float(b[m][ix].sum()) for m in arms[3:]}))
        sel=b['seed']==seed
        for m in arms[3:]:info[m+'_active']=int(np.count_nonzero(b[m][sel]))
        info['age_vs_clock_back']=int(np.count_nonzero(b['age_back'][sel]!=b['clock_back'][sel]))
        info['clock_vs_loo']=int(np.count_nonzero(b['clock'][sel]!=b['loo'][sel]))
        if not info['mixed']:assert all(info[m+'_active']==0 for m in ('loo','clock_back','age_back'))
        groups.append(info)
    b['loo_length']=b['loo'];b['grpo']=b['adv'];b['uniform']=np.full(len(b['w']),1/(65*len(rows)))
    return {k:torch.as_tensor(v,dtype=torch.float32) for k,v in b.items()},details,groups

def train(b,arm,folder):
    start=time.monotonic();w=b['w'];z=b['z'];old=z.log_softmax(-1);ids=(b['ids'].long()-31744)[...,None]
    good=b['y'].bool();h=b['h'];sample=w if arm in ('sft','grpo','loo_length') else b['uniform']
    assert good.any() and abs(float(w.sum())-1)<1e-6
    delta=torch.zeros(256,4096,requires_grad=True);opt=torch.optim.Adam([delta],lr=1e-5)
    def pred(s):return (z+h@(delta.T*s)).log_softmax(-1)
    def kl(q):return (w*(old.exp()*(old-q)).sum(-1).mean(1)).sum()
    def pick(q):return q.gather(-1,ids).squeeze(-1)
    logs=[]
    for step in range(65):
        q=pred(1.);trust=kl(q)
        if arm=='sft':loss=-(w*good*pick(q).mean(1)).sum()/w[good].sum()
        else:
            ratio=(pick(q)-pick(old)).exp();adv=b[arm][:,None]
            loss=-(sample*torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).mean(1)).sum()
        total=loss+.1*trust;assert torch.isfinite(total)
        logs.append(dict(step=step,loss=loss.item(),trust=trust.item(),norm=delta.norm().item()))
        if step==64:break
        opt.zero_grad();total.backward()
        if step==0:
            g=float(delta.grad.norm());assert g>1e-7
        opt.step()
    with torch.no_grad():
        lo,hi=0.,1.
        if kl(pred(hi))<=.006:lo=hi
        else:
            for _ in range(19):
                mid=(lo+hi)/2
                if kl(pred(mid))>.006:hi=mid
                else:lo=mid
        out=delta*lo;value=kl(pred(lo)).item();assert torch.isfinite(out).all() and 0<value<=.006001
        save(folder/f'{arm}_trace.csv',logs)
        return out,dict(arm=arm,frames=len(w),initial_gradient=g,steps=64,scale=lo,kl=value,norm=out.norm().item(),seconds=time.monotonic()-start)

def main(check):
    assert not torch.cuda.is_available();tests()
    if check:
        folder=root/'rehearsal';rows,loader=historical();source=Path('native/base_episodes.csv')
    else:
        folder=root/'kitchen';source=pool/'episodes.csv';table=read(source)
        assert len(table)==64 and len(read(pool/'audit.csv'))==16 and len(read(pool/'groups.csv'))==64
        rows=[r for r in table if int(r['task']) in (0,1)];loader=full_episode
        assert sorted((int(r['seed']),int(r['rep'])) for r in rows)==[(s,i) for k in (0,1) for s in range(97100+100*k,97104+100*k) for i in range(4)]
    ck=folder/'ck';ck.mkdir(parents=True,exist_ok=True);index=folder/'inputs.csv'
    meta=dict(source=sha(source),**{k:sha(Path('horizon')/(k+'.py')) for k in ('risk_train','risk_set','full_groups','expand')})
    if index.exists():assert read(index)==[meta]
    else:save(index,[meta])
    b,details,groups=build(rows,loader);save(folder/'groups.csv',groups);save(folder/'traces.csv',details)
    mixed=sum(g['mixed'] for g in groups);print('mixed',mixed,'layouts',len(groups),'records',len(b['w']),flush=True)
    status=folder/'status.csv';table=folder/'updates.csv';done=read(table) if table.exists() else []
    if not mixed:
        assert not done;save(status,[dict(status='no_mixed_groups',mixed=0,trained=0)]);return
    active=[];mapping=[]
    for a in arms:
        if a=='sft':active.append(a);continue
        same=next((m for m in active if m!='sft' and torch.equal(b[m],b[a]) and (a in ('grpo','loo_length'))==(m in ('grpo','loo_length'))),None)
        if same:mapping.append(dict(arm=a,reason='same_target',reference=same))
        elif not b[a].any():mapping.append(dict(arm=a,reason='no_signal',reference=''))
        else:active.append(a)
    if mapping:save(folder/'skipped.csv',mapping)
    assert [r['arm'] for r in done]==active[:len(done)]
    for r in done:assert sha(Path(r['path']))==r['sha256'] and sha(folder/(r['arm']+'_trace.csv'))==r['trace']
    for a in active[len(done):]:
        p=ck/(a+'.pt');assert not p.exists();out,row=train(b,a,folder)
        tmp=p.with_suffix('.part');torch.save(out,tmp);tmp.replace(p)
        row.update(path=str(p),sha256=sha(p),trace=sha(folder/(a+'_trace.csv')))
        done.append(row);save(table,done);print('trained',row,flush=True)
    save(status,[dict(status='trained',mixed=mixed,trained=len(done))])

if __name__=='__main__':
    assert sys.argv[1:] in (['--rehearse'],['--kitchen'])
    main('--rehearse' in sys.argv)
