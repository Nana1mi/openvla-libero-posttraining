"""CPU preflight of teacher requests, goal order, prefix masking and rollout records."""
from pathlib import Path
import sys
import numpy as np
import torch
from branch import requests,score,validate_goals,arms,teachers,bddl
from packet import exhaustive

def reject(fn,*args):
    try:fn(*args)
    except AssertionError:return
    raise AssertionError('invalid sample accepted')

def check():
    env=Path(sys.executable).parent.parent/'lib/python3.12/site-packages/libero/libero'
    sys.path.insert(0,str(env/'envs'))
    from bddl_utils import robosuite_parse_problem
    assert arms==['base','sft','grpo','first','second','token','packet','hard_prefix']
    class Dummy:
        def prompt(self,p):return np.zeros((1,len(p.split())))
    for k in (2,3):
        p=bddl(env/'bddl_files/libero_10',k)
        goals=robosuite_parse_problem(str(p))['goal_state']
        validate_goals(k,goals);reject(validate_goals,k,goals[::-1])
        for pre in (np.array([[0,0],[1,0],[0,1],[0,0]]),np.array([[1,0]]),np.array([[0,1]])):
            n=len(pre);images=np.arange(n);ids=np.arange(n*7).reshape(n,7)+31744
            calls=[];req=requests(k,pre)
            assert req[0][0].endswith('next put the white mug on the '+('left plate' if k==2 else 'plate'))
            assert req[1][0].endswith('next put the '+('yellow and white mug on the right plate' if k==2 else 'chocolate pudding to the right of the plate'))
            def predict(pi,x,y,prompt):
                j=[p for p,_ in req].index(prompt);calls.append(j)
                np.testing.assert_array_equal(x,np.where(pre[:,j]==0)[0]);np.testing.assert_array_equal(y,ids[x])
                logits=np.zeros((len(x),7,256),dtype=np.float32)
                logits[:,:,j]=1+x[:,None];return logits
            logits,log=score(Dummy(),k,pre,images,ids,predict)
            assert len(calls)==len(log) and sum(r['frames'] for r in log)==int((pre==0).sum())
            for i,row in enumerate(pre):
                for j in (0,1):
                    chosen=1-j if row[j] else j
                    assert (logits[j,i,:,chosen]==1+i).all() and (logits[j,i,:,1-chosen]==0).all()
            batch=dict(ids=torch.as_tensor(ids),first=torch.tensor(logits[0]),second=torch.tensor(logits[1]))
            q=teachers(batch)
            for j in range(7):
                alt=batch['ids'].clone();alt[:,j:]=31999
                updated=teachers(dict(batch,ids=alt))
                for name in ('packet','hard_prefix'):
                    torch.testing.assert_close(q[name][:,:j+1],updated[name][:,:j+1],rtol=0,atol=0)
            for name in ('packet','hard_prefix'):
                torch.testing.assert_close(q[name][pre.any(1)],q['token'][pre.any(1)])
            reject(score,Dummy(),k,pre,images,ids[:,:6],predict)
        for bad in ([[1,1]],[[1,2]],[[0,0,1]]):reject(requests,k,np.array(bad))
    exhaustive()
    print('passed actual BDDL order, prompts, state and ID alignment, completed goal collapse, prefix causality')
    from branch_audit import record,order,read,sha
    for which,goal in [('first',[1,0]),('second',[0,1]),('both',[1,1]),('neither',[0,0])]:
        assert order(np.array([[0,0],goal]))==(-1 if which=='neither' else 2,which)
    folder=Path('horizon/rep');rows=read(folder/'episodes.csv');assert len(rows)==72
    for row in rows:
        p=folder/'test'/f"{row['seed']}_{row['arm']}.npz";assert sha(p)==row['sha256']
        u=np.random.default_rng(100*int(row['seed'])).random((520,7))
        with np.load(p) as x:
            record(row,x,u)
            if row==rows[0]:
                reject(record,row,x,u[::-1]);reject(record,dict(row,layout='bad'),x,u)
                reject(record,dict(row,ok=1-int(row['ok'])),x,u)
    print('passed 72 real trajectory records, all order cases, rejected wrong noise, layout and outcome')

if __name__=='__main__':
    check()
    if Path('horizon/expand/audit.csv').exists():
        from order_support import collect
        collect(False)
