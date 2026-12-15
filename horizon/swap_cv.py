"""Seven-layout fits. Each layout is scored once out and seven times in."""
import os,sys
from pathlib import Path
import numpy as np
import torch
from swap_fit import pool,root,distill
from verify import read,save,sha

out=root/'cv'
methods={'positive':'pos','other':'neg'}


def validate(b,hold):
    assert hold not in b['seed'] and len(b['seed'].unique())==7
    assert abs(float(b['w'].sum())-1)<1e-6
    for s in b['seed'].unique():
        for j in range(6):
            mask=(b['seed']==s)&(b['rep']==j)
            assert mask.any() and abs(float(b['w'][mask].sum())-1/42)<1e-7


def split(b,hold):
    train={k:v[b['seed']!=hold] for k,v in b.items()}
    train['w']/=train['w'].sum();validate(train,hold)
    return train


def inputs():
    for r in read(root/'source.csv'):assert sha(Path(r['path']))==r['sha256']
    b,_=pool(0);seeds=sorted(b['seed'].unique().tolist())
    assert seeds==[91200,91201,91202,91205,91303,91305,91306,91307]
    assert len(b['seed'])==960
    return b,seeds


def fit(b,seeds):
    out.mkdir(exist_ok=True);index=out/'weights.csv'
    configs=[dict(file=str(p),sha256=sha(p)) for p in [Path(__file__),root/'source.csv']]
    source=out/'source.csv'
    if source.exists():assert read(source)==configs
    else:save(source,configs)
    rows=read(index) if index.exists() else []
    expected=[f'{s}_{a}' for s in seeds for a in methods]
    assert [r['name'] for r in rows]==expected[:len(rows)]
    for s in seeds:
        train=split(b,s)
        for a,k in methods.items():
            stem=f'{s}_{a}';ck=out/(stem+'.pt');metrics=out/(stem+'_update.csv');trace=out/(stem+'_train.csv')
            if expected.index(stem)<len(rows):
                r=rows[expected.index(stem)]
                assert sha(ck)==r['sha256'] and sha(trace)==r['trace'] and sha(metrics)==r['metrics']
                continue
            assert not any(p.exists() for p in (ck,trace,metrics))
            delta=distill(train,train['y']>=0,stem,out,teacher=train[k])
            info,=read(metrics);assert 0<float(info['kl'])<=.006001
            tmp=ck.with_suffix('.part');torch.save(delta,tmp);tmp.replace(ck)
            rows.append(dict(name=stem,hold=s,arm=a,train_frames=len(train['w']),held_frames=int((b['seed']==s).sum()),
                             sha256=sha(ck),trace=sha(trace),metrics=sha(metrics)))
            save(index,rows)
    print('finished swap_cv',len(rows),sha(index))


if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1' and torch.get_num_threads()<=2
    b,seeds=inputs()
    if sys.argv[1:]==['--check']:
        for s in seeds:
            train=split(b,s)
            try:validate(train,next(t for t in seeds if t!=s))
            except AssertionError:pass
            else:raise AssertionError('accepted training leakage')
            print('hold',s,len(train['w']),len(b['w'])-len(train['w']))
    elif sys.argv[1:]==['--fit']:fit(b,seeds)
    else:raise ValueError(sys.argv)
