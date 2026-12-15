"""Coverage of planned intervention states, before any intervention. No GPU or evaluation access."""
from original_teacher import pool,root,read,fixed,mode,sha
import os,numpy as np
assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
rows=read(root/'routes.csv');out=[]
for k in range(4):
    failures=[x for x in rows if x['sdpo']=='1' and int(x['task'])==k]
    for i,r in enumerate(failures):
        p=pool/'raw'/(r['seed']+'_'+r['rep']+'.npz')
        assert sha(p)==r['student']
        with np.load(p,allow_pickle=False) as a:
            pre=a['pre'];post=a['post'];which=mode(k,int(r['first']),pre)
            assert not pre.all(1).any()
            for t in (96,256):
                j=int(which[t]);col=1-j if k==0 else j
                assert not pre[t,col]
                out.append(dict(task=k,seed=r['seed'],rep=r['rep'],t=t,planned=int(i<2),prior_goals=int(pre[t].sum()),subgoal=j,
                    any_prior=int(pre[:t+1].any()),target_logged_96=int(post[t:t+96,col].any()),remaining_logged=int(post[t:,col].any()),frames_with_progress=int(pre.any(1).sum())))
assert len(out)==34 and sum(a['planned'] for a in out)==12
fixed(pool.parent/'original_evidence'/'intervention_coverage.csv',out)
for x in (out,[a for a in out if a['planned']]):
    print(len(x),{k:sum(r[k] for r in x) for k in ('prior_goals','subgoal','any_prior','target_logged_96','remaining_logged')})
