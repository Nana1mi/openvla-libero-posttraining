"""Read only committed panel batches; never replace a previously audited batch."""
import os, sys, time, fcntl
from pathlib import Path
import numpy as np
from draw_check import commands, draws, cfg, read, save, sha, test

folder=Path('horizon/prefix_paths')
out=folder/'batches'
arms=['base','sft','logged_fwd','logged_hard','fresh_fwd','fresh_hard','guided_fwd','guided_hard']
order=[(102100+100*k+i,k,arm) for k in range(3) for i in range(4) for arm in arms]


def verify(rows,start):
    assert len(rows)==16 and start in range(0,96,16)
    result=[]
    for r,(s,k,a) in zip(rows,order[start:start+16]):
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
    assert sha(folder/'weights.csv')=='5a37ab98f3e39f76e14c1df0d8e14643f3c310a294501628965285df543cd551'
    source=folder/'episodes.csv';rows=read(source) if source.exists() else []
    assert len(rows)%16==0 and len(rows)<=96
    for start in range(0,len(rows),16):
        end=start+16;part=rows[start:end];snap=out/f'episodes_{end}.csv';dest=out/f'draws_{end}.csv'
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
        if n==96 or sys.argv[1]=='--once':break
        if not (Path('/proc')/sys.argv[2]).exists():
            n=audit();assert n==96,'upstream stopped before completing all batches';break
        time.sleep(45)
    print('audited',n,flush=True)
