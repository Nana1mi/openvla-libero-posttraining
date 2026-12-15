"""Research host CPU only, one real group integration check for non-teacher arms, no heads used downstream."""
import os,torch
from original_fit import fit,load,sha,pool,root,read,fixed
from original_teacher import group
assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
torch.set_num_threads(2)
f=pool/'episodes_8.csv'
assert sha(f)=='0e3f35dc8eede69ad9d6bd4d61c0f0d489755ec00be80648262cff8edd6d7eb3'
r=read(f);assert len(r)==8 and len(read(pool/'checked_8.csv'))==8
for row,(a,j,mask) in zip(r,group([int(t['ok']) for t in r])):
    row.update(adv=a,available=0)
x=load(r,'cpu');rows=[]
for arm in ('sft','grpo'):
    state,tr,axes=fit(x,arm,steps=1)
    assert state['step']==1 and tr[0]['tokens']==22519 and tr[0]['delta']>0 and not axes
    rows.append(tr[0]);print(arm,tr[0],flush=True)
fixed(pool/'sanity.csv',rows)
