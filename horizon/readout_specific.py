"""Measure whether a shift that agrees with one prompt also agrees with the other."""
import os
import numpy as np
import torch
from readout import root,dataset,sets,methods
from readout_check import immutable,heads,projected
from verify import read,sha


@torch.no_grad()
def run():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1' and torch.get_num_threads()<=2
    folder=sets[1][1];b,_=dataset(1);models,_=heads();rows=[];summary=[];counts=[]
    p=root/'movement_folds.csv';assert sha(p)=='766d52308fcc55cdefc5e9a9a62670ec938c87dc326bfc7b8ecbae5660d13b8c'
    factors=read(p);assert len(factors)==72
    for s in sorted(b['seed'].unique().tolist()):
        ix=b['seed']==s;z=b['z'][ix].double();old=z.log_softmax(-1);w=b['w'][ix].double();w/=w.sum()
        with np.load(folder/'raw'/f't{s}.npz',allow_pickle=False) as x:
            for k in ('ids','rep','step','pos','z','h'):np.testing.assert_array_equal(x[k],b[k][ix].numpy())
            target=int(x['target']);pre=x['pre'][:,-2:];assert np.isin(pre,[0,1]).all() and target in (0,1)
            keep=torch.tensor((pre[:,target]==0)&(pre[:,1-target]==1))
            assert keep[b['step'][ix]==0].all() and keep.any()
            pos=torch.tensor(x['pos']).double().log_softmax(-1);neg=torch.tensor(x['neg']).double().log_softmax(-1)
        counts.append(dict(seed=s,task=int(b['task'][ix][0]),target=target,total=len(w),valid=int(keep.sum()),mass=float(w@keep.double())))
        for r in factors:
            if int(r['hold'])!=s:continue
            name=r['kind']+'_'+r['method'];v=projected(b['h'][ix],name,models[name])
            cur=(z+float(r['scale'])*v).log_softmax(-1)
            gain=lambda q:(old.exp()*(old-q)-cur.exp()*(cur-q)).sum(-1)
            good=gain(pos);other=gain(neg);contrast=((cur.exp()-old.exp())*(pos-neg)).sum(-1)
            assert abs(float(w@good.mean(1))-float(r['matched_gain']))<1e-8
            torch.testing.assert_close(contrast,good-other,atol=1e-10,rtol=1e-9)
            for phase,eligible in [('valid',keep),('start',b['step'][ix]==0)]:
                weight=w*eligible;weight/=weight.sum()
                for axis,sl in [('all',slice(None)),('xyz',slice(3)),('rot',slice(3,6)),('grip',slice(6,7))]:
                    values={k:float(weight@a[:,sl].mean(1)) for k,a in [('positive',good),('other',other),('contrast',contrast)]}
                    rows.append(dict(method=r['method'],kind=r['kind'],seed=s,phase=phase,axis=axis,**values))
    assert len(rows)==576 and sum(r['total'] for r in counts)==1135
    print('total / valid',sum(r['total'] for r in counts),sum(r['valid'] for r in counts))
    for method in methods:
        for kind in ('full','lora','silu'):
            for phase in ('valid','start'):
                use=[r for r in rows if r['kind']==kind and r['method']==method and r['axis']=='all' and r['phase']==phase]
                assert len(use)==8
                means={k:float(np.mean([r[k] for r in use])) for k in ('positive','other','contrast')}
                summary.append(dict(method=method,kind=kind,phase=phase,**means,positive_contrast=sum(r['contrast']>0 for r in use)))
                if phase=='valid':print(summary[-1])
    immutable('specific_counts',counts);immutable('specific_layouts',rows);immutable('specific',summary)
    print('verified specific',sha(root/'specific.csv'))


if __name__=='__main__':run()
