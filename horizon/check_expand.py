"""CPU protocol tests and post-collection verification, without loading the policy."""
import sys,hashlib
import numpy as np
from pathlib import Path
from tempfile import TemporaryDirectory
from expand import tasks,progress,bddl,check,root,read,save,repeats

def preflight():
    env=Path(sys.executable).parent.parent/'lib/python3.12/site-packages/libero/libero'
    sys.path.insert(0,str(env/'envs'))
    from bddl_utils import robosuite_parse_problem
    for k,(_,lang,goals,j) in enumerate(tasks):
        p=bddl(env/'bddl_files/libero_10',k);problem=robosuite_parse_problem(str(p))
        actual=tuple(g[0].lower() for g in problem['goal_state']);assert actual==goals,(actual,goals)
        print(k,lang,problem['goal_state'])
        post=np.array([[0,0],[1,0],[0,0],[0,1],[1,1]])
        a=progress(k,post)
        assert a['first']==(4 if j==1 else 2) and a['empty_close']==int(j is not None) and a['lost']==int(j!=1)
        assert progress(k,np.zeros((10,2)))['first']==-1
    with TemporaryDirectory() as temp:
        path=Path(temp)/'unit.npz';rgb=np.zeros((1,224,224,3),dtype=np.uint8)
        example=dict(seed=97100,task=0,rep=0,ok=1,initial='a',reward=np.array([0.,1.]),pre=np.array([[0,0],[0,1]]),
                     post=np.array([[0,1],[1,1]]),u=np.random.default_rng(9710000).random((2,7)),idx=[0],hidden=np.zeros((1,7,4096)),
                     imagesha=[hashlib.sha256(rgb.tobytes()).hexdigest()]*2,rgb=rgb,ids=np.full((2,7),31900),logits=np.zeros((2,7,256)),
                     actions=np.ones((2,7)),states=[0,1],stats=[0,1],grip=[0,1])
        np.savez(path,**example);assert check(path,0,97100,0)['first']==1
        for change in [dict(imagesha=['bad']*2),dict(post=[[0,1],[0,1]]),dict(u=np.zeros((2,7))),dict(reward=[1.,1.])]:
            np.savez(path,**{**example,**change})
            try:check(path,0,97100,0)
            except AssertionError:continue
            raise AssertionError(change)
    print('preflight: passed')

def audit():
    table=read(root/'episodes.csv');assert len(table)==64;totals=[];signatures=set()
    for k in range(4):
        for s in range(97100+100*k,97104+100*k):
            rows=[r for r in table if int(r['seed'])==s];assert len(rows)==repeats
            for j,row in enumerate(rows):
                p=root/'raw'/f'{s}_{j}.npz';expected=check(p,k,s,j)
                assert row=={key:str(val) for key,val in expected.items()}
                with np.load(p) as x:
                    frame=(x['states'][0],x['grip'][0],x['rgb'][0],x['pre'][0])
                    if j==0:ref=frame
                    for a,b in zip(ref,frame):np.testing.assert_array_equal(a,b)
            assert len({r['initial'] for r in rows})==1 and rows[0]['initial'] not in signatures
            signatures.add(rows[0]['initial'])
            totals.append(dict(task=k,seed=s,successes=sum(int(r['ok']) for r in rows),reach=sum(int(r['first'])>0 for r in rows),
                               empty_close=sum(int(r['empty_close']) for r in rows),lost=sum(int(r['lost']) for r in rows),steps=sum(int(r['n']) for r in rows)))
    save(root/'audit.csv',totals);print('verified:',len(signatures),'layouts',sum(r['steps'] for r in totals),'steps')

if __name__=='__main__':
    preflight()
    if '--audit' in sys.argv:audit()
