"""Withhold all six continuations of a layout, including in trust-region fitting."""
import os
from pathlib import Path
import numpy as np
import torch
from coverage_probe import kl
from readout import fit,dataset,root
from readout_check import projected
from verify import read,save,sha

out=root/'cv'


def train_or_load(rows,b,kind,method,hold):
    name=f'{kind}_{hold}_{method}';p=out/(name+'.pt');log=out/(name+'.csv')
    known=[r for r in rows if r['name']==name]
    if not known:
        assert not p.exists() and not log.exists()
        model,trace,info=fit(b,kind,method)
        tmp=p.with_suffix('.part');torch.save(model,tmp);tmp.replace(p);save(log,trace)
        rows.append(dict(name=name,**info,sha256=sha(p),trace=sha(log)))
        save(out/'updates.csv',rows);known=[rows[-1]]
    row,=known;assert sha(p)==row['sha256'] and sha(log)==row['trace']
    params=torch.load(p,map_location='cpu',weights_only=True)
    lp=b['z'].double().log_softmax(-1)
    q=(b['z'].double()+projected(b['h'],name,params)).log_softmax(-1)
    actual=float(b['w'].double()@kl(lp,q));assert abs(actual-float(row['kl']))<1e-6 and 0<actual<=.006001
    return params


def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1' and torch.get_num_threads()<=2
    original=Path('horizon/layout_cv/folds.csv')
    assert sha(original)=='64ee1b5eb9aff5a520dee4e6544052fc839a4f1e125c564ed39f6462bb583ef1'
    out.mkdir(exist_ok=True);data,_=dataset(0);results=[]
    for r in read(root/'source.csv'):assert sha(Path(r['path']))==r['sha256']
    src=[dict(path=str(p),sha256=sha(p)) for p in (original,Path(__file__),Path('horizon/readout_check.py'),root/'source.csv')]
    if (out/'source.csv').exists():assert read(out/'source.csv')==src
    else:save(out/'source.csv',src)
    rows=read(out/'updates.csv') if (out/'updates.csv').exists() else []
    holds=sorted(data['seed'][data['y']==0].unique().tolist());assert holds==[91200,91202,91305,91306]
    for s in holds:
        mask=data['seed']==s;train={k:v[~mask] for k,v in data.items()};test={k:v[mask] for k,v in data.items()}
        train['w']/=train['w'].sum()
        assert train['seed'].unique().numel()==7 and s not in train['seed'] and test['rep'].unique().numel()==6
        for kind in ('lora','silu'):
            probs=[]
            for method in ('soft_success','opsd'):
                par=train_or_load(rows,train,kind,method,s)
                probs.append((test['z'].double()+projected(test['h'],kind+'_'+method,par)).log_softmax(-1))
            a,b=probs;q=test['pos'].double().log_softmax(-1)
            gain=kl(a,q)-kl(b,q);tv=(a.exp()-b.exp()).abs().sum(-1).mean(1)/2
            for y in (0,1):
                ix=test['y']==y;w=test['w'][ix].double();w/=w.sum()
                ref,=[r for r in read(original) if r['split']=='out' and int(r['seed'])==s and int(r['success'])==y]
                assert int(ref['frames'])==int(ix.sum())
                results.append(dict(seed=s,kind=kind,success=y,frames=int(ix.sum()),gain=float(w@gain[ix]),
                                    full_gain=ref['teacher_gain'],tv=float(w@tv[ix])))
                print(results[-1],flush=True)
    assert len(rows)==len(results)==16
    if (out/'folds.csv').exists():assert read(out/'folds.csv')==[{k:str(v) for k,v in r.items()} for r in results]
    else:save(out/'folds.csv',results)
    for kind in ('lora','silu'):
        for y in (0,1):
            values=[r['gain'] for r in results if r['kind']==kind and r['success']==y]
            print(kind,y,np.mean(values),sum(x>0 for x in values))
    print('verified readout cv',sha(out/'folds.csv'))


if __name__=='__main__':main()
