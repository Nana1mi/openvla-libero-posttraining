"""Read only committed panel batches; never replace a previously audited batch."""
import os, sys, time, fcntl
from pathlib import Path
import numpy as np
from draw_check import commands, draws, cfg, read, save, sha, test

folder=Path('horizon/breadth_eval')
out=folder/'batches'
arms=['base']+[f'{a}_{j}' for a in ['w2','d2','d4','ws','ds'] for j in range(2)]
order=[(107100+100*k+i,k,arm) for k in range(4) for i in range(6) for arm in arms]


def verify(rows,start):
    assert len(rows)==22 and start in range(0,264,22)
    result=[]
    for r,(s,k,a) in zip(rows,order[start:start+22]):
        assert (int(r['seed']),int(r['task']),r['arm'])==(s,k,a)
        f=folder/'test'/f'{s}_{a}.npz';assert sha(f)==r['sha256']
        with np.load(f,allow_pickle=False) as data:
            ids=data['ids'];u=data['u'];n=int(r['n']);y=int(r['ok'])
            assert ids.shape==(n,7) and 0<n<=520 and (n==520 or y==1)
            assert y==int(data['ok'])==int(data['reward'][-1]>0)==int(data['post'][-1,-2:].sum()==2)
            assert not (data['reward'][:-1]>0).any() and str(data['initial'])==r['initial']
            np.testing.assert_array_equal(u,np.random.default_rng(100*s).random((n,7)))
            err=commands(ids,data['actions']);checks=draws(data['logits'],ids,u,data['stats'],a=='base')
            if a=='base':layout=(r['initial'],r['layout'])
            assert layout==(r['initial'],r['layout'])
            result.append(dict(seed=s,arm=a,n=n,ok=y,error=err,sha256=r['sha256'],**checks))
    return result


def audit():
    assert sha(folder/'weights.csv')=='f385bd69c9c6a42e6a34a19e3988ffe828692338dbad0fb3a2f8ae8bd8120544'
    source=folder/'episodes.csv';rows=read(source) if source.exists() else []
    assert len(rows)%22==0 and len(rows)<=264
    for start in range(0,len(rows),22):
        end=start+22;part=rows[start:end];snap=out/f'episodes_{end}.csv';dest=out/f'draws_{end}.csv'
        if dest.exists():
            assert read(snap)==rows[:end] and [r['sha256'] for r in read(dest)]==[r['sha256'] for r in part]
            continue
        result=verify(part,start)
        if snap.exists():assert read(snap)==rows[:end]
        else:save(snap,rows[:end])
        save(dest,result)
        print('batch through',end,'tokens',sum(r['tokens'] for r in result),'naive',sum(r['naive_miss'] for r in result),
              'sha256',sha(snap),sha(dest),flush=True)
    return len(rows)


if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
    follow=len(sys.argv)==3 and sys.argv[1]=='--follow' and sys.argv[2].isdigit()
    assert follow or sys.argv[1:]==['--once']
    test();out.mkdir(exist_ok=True)
    lock=(out/'.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    print('started',os.getpid(),sys.argv[1:],flush=True)
    while True:
        n=audit()
        if n==264 or sys.argv[1]=='--once':break
        if not (Path('/proc')/sys.argv[2]).exists():
            n=audit();assert n==264,'upstream stopped before completing all batches';break
        time.sleep(45)
    print('audited',n,flush=True)
