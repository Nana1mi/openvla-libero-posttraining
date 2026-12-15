"""CPU only. Exercise all five actual round-one checkpoint resumes on artificial inputs, then discard."""
import sys,os
sys.argv.append('sft')
from online2_fit import fit,torch,arms,parent,home,read
from online2_eval import plan
from online2_teacher import group
assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
assert len(plan())==192 and len({r['seed'] for r in plan()})==32
torch.manual_seed(77)
n=56
grouped=group([1,0,1,0,0,0,0,0])
for arm in arms:
    prev=parent(arm)
    h=torch.randn(n,4096).half()
    z=torch.randn(n,256)
    y=torch.tensor([i//7 in (0,2) for i in range(n)])
    x=dict(h=h,z=z,behavior=z+h.float()@prev['delta'].T,th=h,tz=z.half(),
        adv=torch.tensor([grouped[i//7][0] for i in range(n)]),y=y,avail=torch.ones_like(y),
        ids=torch.arange(n))
    st,trace,axes=fit(x,arm,steps=10,chunk=19)
    assert st['step']==20 and len(trace)==10 and trace[-1]['step']==20
    assert int(next(iter(st['optimizer']['state'].values()))['step'])==20
    assert trace[-1]['update_norm']>0 and float(trace[-1]['kl_behavior'])>0
    assert (len(axes)==70)==(arm in ['route','srpo','sdpo'])
    assert (not torch.equal(st['ema'],prev['ema']))==bool(axes)
    assert trace[0]['den']==(14 if arm=='sft' else 56)
    print('verified resume',arm,st['step'])
print('verified CPU-only resume without saving weights')
