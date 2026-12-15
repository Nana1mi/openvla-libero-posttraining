"""CPU-only sibling-informativeness analysis; no policy, prefix or teacher response edits."""
from original_teacher import mode,history,sha,read,fixed,pool
from pathlib import Path
import os,numpy as np,sys
assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
n=int(sys.argv[1]);d=Path('horizon/original_evidence');d.mkdir(exist_ok=True)
rows=read(pool/(f'episodes_{n}.csv' if n<32 else 'episodes.csv'))
assert len(rows)==n and n%8==0 and len(read(pool/f'checked_{n}.csv'))==n
summary=[]
for k in range(n//8):
    data=rows[k*8:k*8+8];correct={};pre=[]
    for j,r in enumerate(data):
        f=Path(r['file']);assert sha(f)==r['sha256']
        with np.load(f,allow_pickle=False) as x:
            pre.append(x['pre'])
            if int(r['ok']):correct[j]=history(k,x['post'])
    count=0;change=0;vsfixed=0;early=0;done=0
    for j,p in enumerate(pre):
        if j in correct or not correct:continue
        actual=mode(k,correct[min(correct)][0],p);fixed_order=mode(k,0,p)
        count+=len(p);vsfixed+=int((actual!=fixed_order).sum())
        if len(set(i for i,tie in correct.values()))>1:change+=int((mode(k,1,p)!=fixed_order).sum())
        early+=int((~p.any(1)).sum());done+=int(p.any(1).sum())
    summary.append(dict(task=k,seed=data[0]['seed'],success=len(correct),orderAB=sum(i==0 for i,t in correct.values()),orderBA=sum(i==1 for i,t in correct.values()),ties=sum(t for i,t in correct.values()),failed_frames_with_sibling=count,no_goal_yet_or_lost=early,one_goal=done,changed_if_other_order_available=change,changed_from_instruction_order=vsfixed))
    print(summary[-1])
fixed(d/f'orders_{n}.csv',summary)
