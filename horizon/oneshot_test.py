"""CPU tests with synthetic tokens. No test layouts or rewards."""
from oneshot_roll import *
from oneshot_check import compare
assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
assert spec('p1B')[1]=='B' and spec('p2F')[1]=='F1'
assert source('E',1)==source('F',1)=='B' and source('G',1)=='S'
assert poolname('D',1)==poolname('C',1)=='p1A'
assert len({poolname(a,2) for a in names})==5
for m in range(9):
    y=[1]*m+[0]*(8-m)
    rows=group(y)
    assert sum(d for _,_,d in rows)==(8-m if m else 0)
    assert all((abs(v)>0)==(0<m<8) for v,_,_ in rows)
    for j,(v,sib,d) in enumerate(rows):
        assert sib!=j and (sib<0 or y[sib])
        assert d==int(not y[j] and m>0)
    x=dict(y=torch.tensor(y).bool(),avail=torch.tensor([s>=0 for _,s,_ in rows]))
    off,g,d=masks(x,'srpo')
    assert int(d.sum())==sum(t[2] for t in rows) and (g^d).all() and not off.any()
torch.manual_seed(10)
x=dict(th=torch.randn(8,16),tz=torch.randn(8,256))
d=torch.tensor([0,0,0,1,1,1,1,1]).bool();g=~d
q,h,wt=teacher(x,torch.zeros(256,16),d,True)
assert not q.requires_grad and torch.allclose(wt,(-h).exp()/(-h).exp().mean())
z=torch.randn(8,256,requires_grad=True);p=z.log_softmax(-1)
t=terms(p,p.detach(),torch.zeros(8,dtype=torch.long),g.float(),q,wt,torch.zeros_like(g),g,d)
sum(t).backward()
assert torch.isfinite(z.grad).all() and z.grad[g].norm()>0 and z.grad[d].norm()>0
assert compare('test',[1]*5,[0]*5)['p']==.0625
assert demo_images().shape==(387,224,224,3)
print('verified nine full-group patterns, gradient branches, weights, plan and demo')
