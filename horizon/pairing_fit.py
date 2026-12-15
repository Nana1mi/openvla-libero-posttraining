"""Three matchings of four binary outcomes, a mean surrogate and an RMS control."""
import os,sys
from pathlib import Path
from itertools import product
import numpy as np
import torch
from breadth_train import source,assign,batch,train,read,save,sha

root=Path('horizon/pairing')
prev=Path('horizon/breadth_heads/rehearsal')
new=('cross1','cross2','mean','rms')
all_arms=('d2',*new,'d4')
eps=1e-8


def pair_values(y):
    y=np.asarray(y,dtype=float);assert y.shape==(4,) and np.isin(y,[0,1]).all()
    a=np.array([y-y[ix] for ix in ([1,0,3,2],[2,3,0,1],[3,2,1,0])])/(1+2*eps)
    expected=(y-(y.sum()-y)/3)/(1+2*eps)
    np.testing.assert_allclose(a.mean(0),expected,rtol=0,atol=1e-14)
    return a


def unit():
    for bits in product((0,1),repeat=4):
        a=pair_values(bits)
        assert (a.sum(1)==0).all() and (a.min(0)*a.max(0)>=0).all()
        for r in (.1,.8,.91,1.,1.12,1.2,1.6):
            def obj(v):return np.minimum(r*v,np.clip(r,.8,1.2)*v)
            np.testing.assert_allclose(obj(a).mean(0),obj(a.mean(0)),rtol=0,atol=1e-14)
    print('passed all 16 outcome patterns, including clipping and both uniform groups')


def plan(spec,f):
    ix,d2,_=assign(spec,'d2',f);other,d4,_=assign(spec,'d4',f);assert ix==other
    vals={k:{} for k in all_arms};records=[]
    for s in sorted({spec[i]['seed'] for i in ix}):
        ids=sorted([i for i in ix if spec[i]['seed']==s],key=lambda i:(spec[i]['wide'],spec[i]['rep']))
        assert [spec[i]['wide'] for i in ids]==[0,0,1,1]
        assert len({spec[i]['sig'] for i in ids})==1
        y=[spec[i]['y'] for i in ids];a=pair_values(y)
        for j,i in enumerate(ids):
            assert abs(a[0,j]-d2[i])<1e-12
            for k,v in zip(('d2','cross1','cross2'),a[:,j]):vals[k][i]=float(v)
            vals['mean'][i]=float(a[:,j].mean());vals['d4'][i]=d4[i]
    factor=np.linalg.norm([d4[i] for i in ix])/np.linalg.norm([vals['mean'][i] for i in ix])
    vals['rms']={i:float(factor*vals['mean'][i]) for i in ix}
    for a,v in vals.items():
        assert set(v)==set(ix) and abs(sum(v.values()))<1e-10 and max(map(abs,v.values()))>0
    for i in ix:
        d=spec[i];records.append(dict(fold=f,task=d['task'],seed=d['seed'],rep=d['rep'],wide=d['wide'],
            ok=d['y'],frames=d['frames'],factor=factor,**{a:v[i] for a,v in vals.items()}))
    return ix,vals,records


def fixed(path,rows):
    if path.exists():assert read(path)==[{k:str(v) for k,v in r.items()} for r in rows]
    else:save(path,rows)


def run(fit):
    unit();pool,spec,data=source('rehearsal');assert len(spec)==64
    assert sha(prev/'updates.csv')=='462082f206b9893f6519f92c848f2bd8d623cd6772aadd92bc12671242290d6c'
    for r in read(prev/'source.csv'):assert sha(Path(r['path']))==r['sha256']
    root.mkdir(exist_ok=True)
    files=[Path(__file__),prev/'source.csv',prev/'updates.csv',pool/'episodes.csv',Path('horizon/breadth/design.csv')]
    fixed(root/'source.csv',[dict(path=str(p),sha256=sha(p)) for p in files])
    plans={};details=[]
    for f in range(2):
        ix,vals,records=plan(spec,f);details.extend(records)
        print('fold',f,'rms scale',records[0]['factor'],'nonzero',{a:sum(x!=0 for x in v.values()) for a,v in vals.items()})
        for a in new:plans[f'{a}_{f}']=(ix,vals[a])
    fixed(root/'labels.csv',details)
    if not fit:return
    index=root/'updates.csv';done=read(index) if index.exists() else []
    assert [r['name'] for r in done]==list(plans)[:len(done)]
    for j,(name,(ix,adv)) in enumerate(plans.items()):
        folder=root/name;folder.mkdir(exist_ok=True);dst=folder/'delta.pt';trace=folder/'grpo_trace.csv'
        if j<len(done):
            r=done[j];assert sha(dst)==r['sha256'] and sha(trace)==r['trace'];continue
        assert not dst.exists() and not trace.exists()
        b=batch(spec,data,ix,adv);print('start',name,flush=True)
        head,row=train(b,{},'grpo',folder)
        tmp=dst.with_suffix('.part');torch.save(head,tmp);tmp.replace(dst)
        done.append(dict(name=name,path=str(dst),sha256=sha(dst),trace=sha(trace),**row))
        save(index,done)
    print('complete',len(done),sha(index))


if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1' and torch.get_num_threads()<=2
    assert sys.argv[1:] in (['--fit'],['--check']);run(sys.argv[1]=='--fit')
