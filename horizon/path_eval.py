"""Evaluate success on fresh simulator layouts. No prompt or oracle at test time."""
import sys
from pathlib import Path
import numpy as np
import torch
import verify,decode_audit
from verify import read,save,sha
from prefix_paths import root,cache
from path_train import fit,arms

spec=[(k,list(range(102100+100*k,102104+100*k))) for k in range(3)]

def check():
    from check_paths import check as test
    test();rows=read(root/'regression/updates.csv')
    assert [r['arm'] for r in rows]==['sft','logged_fwd','logged_hard'] and max(float(r['relative_l2']) for r in rows)<.002
    assert len(arms)==len(set(arms))==8 and len({s for k,ss in spec for s in ss})==12
    print('path preflight passed',arms,spec)

def audit():
    partial='--partial' in sys.argv;d=cache(None);table=read(root/'updates.csv')
    assert [r['arm'] for r in table]==arms[1:]
    old=torch.from_numpy(d['z'][0]).double().log_softmax(-1);h=torch.from_numpy(d['h'][0]).double()
    w=torch.from_numpy(d['w']);assert abs(float(w.sum())-1)<1e-12
    for a,r in zip(read(root/'weights.csv'),table):
        path=Path(a['path']);assert sha(path)==a['sha256'] and a['arm']==r['arm']
        head=torch.load(path,map_location='cpu',weights_only=True).double()
        cur=(old+h@head.T).log_softmax(-1);trust=float(w@((old.exp()*(old-cur)).sum(-1).mean(1)))
        assert 0<trust<=.006001 and abs(trust-float(r['kl']))<1e-6
    verify.panels['prefix_paths']=(102100,arms);verify.audit('prefix_paths',partial);decode_audit.main('prefix_paths')
    rows=read(root/'episodes.csv');assert len(rows)%16==0
    for earlier in ('rep','curve','transfer','balance','eight'):
        prev=read(Path('horizon')/earlier/'episodes.csv')
        for key in ('initial','seed','layout'):assert not {r[key] for r in rows}&{r[key] for r in prev}
    if partial:return
    table=[r for r in read(root/'pairs.csv') if r['arm']=='guided_fwd' and r['reference']=='fresh_fwd']
    assert len(table)==5;save(root/'primary.csv',table);print(table)

def run():
    from rep import run_panel
    from policy import Native
    check();index=root/'index.csv';pi=Native() if not index.exists() or len(read(index))<8 else None
    data=cache(pi);del pi
    heads=fit(data);del data
    run_panel(root,arms,heads.cuda(),spec,2)

if __name__=='__main__':
    if '--check' in sys.argv:check()
    elif '--audit' in sys.argv:audit()
    else:run()
