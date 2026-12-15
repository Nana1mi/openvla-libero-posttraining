"""Audit each held-out layout and decompose swap response into magnitude and alignment."""
import os,sys
import numpy as np
import torch
from pathlib import Path
from swap_cv import inputs,out,methods
from verify import read,save,sha


def project(a,b,contrast,w):
    # All inputs except w are [frames,7,256]. Center per conditional distribution.
    m=(a+b)/2;delta=a-b
    c=contrast-(m*contrast).sum(-1,keepdim=True)
    def avg(x):return float(w@x.sum(-1).mean(1))
    change=avg(delta.square()/m.clamp_min(1e-300))**.5
    signal=avg(m*c.square())**.5
    response=avg(delta*contrast);assert abs(response-avg(delta*c))<1e-10
    alignment=response/(change*signal) if change*signal>0 else 0.
    assert abs(alignment)<=1+1e-8 and abs(response-change*signal*alignment)<1e-10
    return dict(response=response,change=change,signal=signal,alignment=alignment,tv=.5*avg(abs(delta)))


def tests():
    a=torch.tensor([[[.75,.25]]],dtype=torch.float64);b=1-a
    w=torch.ones(1,dtype=torch.float64);c=a.log()-b.log()
    for y,z,s in [(a,b,1),(b,a,-1),(a,a,0)]:
        row=project(y,z,c,w);assert abs(row['alignment']-s)<1e-10
        other=project(y,z,c+9,w);assert max(abs(v-other[k]) for k,v in row.items())<1e-10


def verified(b,r,s,name):
    assert int(r['hold'])==s and r['arm']==name and r['name']==f'{s}_{name}'
    path=out/(r['name']+'.pt');log=out/(r['name']+'_train.csv');meta=out/(r['name']+'_update.csv')
    assert sha(path)==r['sha256'] and sha(log)==r['trace'] and sha(meta)==r['metrics']
    trace=read(log);row,=read(meta);assert [int(t['step']) for t in trace]==list(range(65))
    delta=torch.load(path,map_location='cpu',weights_only=True);assert delta.shape==(256,4096)
    assert delta.dtype==torch.float32 and torch.isfinite(delta).all() and not delta.requires_grad
    assert abs(float(delta.norm())-float(row['norm']))<1e-6
    hold=b['seed']==s;assert int(hold.sum())==int(r['held_frames'])
    assert int((~hold).sum())==int(r['train_frames'])==int(row['rows'])
    z=b['z'].double();old=z.log_softmax(-1);diff=b['h'].double()@delta.double().T
    cur=(z+diff).log_softmax(-1);q=b[methods[name]].double().log_softmax(-1)
    def div(x,y):return (x.exp()*(x-y)).sum(-1).mean(1)
    w=b['w'].double()*(~hold);w/=w.sum()
    assert abs(float(w@div(old,cur))-float(row['kl']))<1e-6 and 0<float(row['kl'])<=.006001
    assert abs(float(w@div(old,q))-float(trace[0]['loss']))<2e-5
    pre=(z+diff/float(row['scale'])).log_softmax(-1)
    assert abs(float(w@div(pre,q))-float(trace[-1]['loss']))<2e-5
    return cur


@torch.no_grad()
def audit(partial):
    tests();b,seeds=inputs();rows=read(out/'weights.csv');details=[]
    for r in read(out/'source.csv'):assert sha(Path(r['file']))==r['sha256']
    assert 2<=len(rows)<=16 and (partial or len(rows)==16)
    p=b['pos'].double().log_softmax(-1);n=b['neg'].double().log_softmax(-1);old=b['z'].double().log_softmax(-1)
    for i,s in enumerate(seeds[:len(rows)//2]):
        a,r=[verified(b,rows[i*2+j],s,name) for j,name in enumerate(methods)]
        for t in seeds:
            ix=b['seed']==t;w=b['w'][ix].double();w/=w.sum()
            assert all(abs(float(w[b['rep'][ix]==j].sum())-1/6)<1e-6 for j in range(6))
            contrast=p[ix]-n[ix];x=a[ix].exp();y=r[ix].exp();ref=old[ix].exp()
            def pref(u):return float(w@((u-ref)*contrast).sum(-1).mean(1))
            v=project(x,y,contrast,w);assert abs(v['response']-pref(x)+pref(y))<1e-10
            details.append(dict(hold=s,seed=t,task=int(b['task'][ix][0]),split='out' if s==t else 'in',
                                positive=pref(x),other=pref(y),**v))
    if partial:
        print('verified complete pairs',len(details)//8);return
    fields=['positive','other','response','change','signal','alignment','tv'];by=[];summary=[]
    for s in seeds:
        for split in ('in','out'):
            subset=[r for r in details if r['seed']==s and r['split']==split]
            assert len(subset)==(7 if split=='in' else 1)
            by.append(dict(seed=s,task=subset[0]['task'],split=split,**{k:float(np.mean([r[k] for r in subset])) for k in fields}))
    for task in (-1,0,1):
        for split in ('in','out'):
            part=[r for r in by if r['split']==split and (task<0 or task==r['task'])]
            summary.append(dict(task=task,split=split,layouts=len(part),positive_count=sum(r['response']>0 for r in part),
                                **{k:float(np.mean([r[k] for r in part])) for k in fields}))
            print(summary[-1],flush=True)
    for name,table in [('scores',details),('by_layout',by),('summary',summary)]:
        path=out/(name+'.csv')
        if path.exists():assert read(path)==[{k:str(v) for k,v in r.items()} for r in table]
        else:save(path,table)
    print('verified swap_cv',sha(out/'weights.csv'),sha(out/'summary.csv'))


if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1' and torch.get_num_threads()<=2
    assert sys.argv[1:] in ([],['--partial'])
    audit('--partial' in sys.argv)
