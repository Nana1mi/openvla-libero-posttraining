"""CPU algebra, exact routing and optimizer regression tests; no environment interaction."""
import itertools,sys,os,math
from pathlib import Path
import numpy as np,torch
from original_teacher import group,history,mode
from original_fit import terms,js,masks,teacher,fit,arms
assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
torch.set_num_threads(2);torch.manual_seed(121100)
for y in itertools.product((0,1),repeat=8):
    z=group(y);assert abs(sum(a for a,b,c in z))<1.e-10
    for j,(a,b,c) in enumerate(z):
        assert c==(not y[j] and any(y)) and (b>=0)==(sum(y)>y[j]) and b!=j
        assert (a==0)==(sum(y) in (0,8))
        if b>=0:assert y[b]
for k in range(4):
    for x in (0,1):
        j=1-x if k==0 else x
        pre=np.zeros((3,2),int);pre[1,j]=1;pre[2,1-j]=1
        assert history(k,np.array([pre[1],[1,1]]))[0]==x
        assert mode(k,x,pre).tolist()==[x,1-x,x]
p=torch.randn(11,256,dtype=torch.float64,requires_grad=True);q=torch.randn_like(p,requires_grad=True)
p0=p.log_softmax(-1);q0=q.log_softmax(-1)
a=js(p0,q0)
assert (a>=0).all() and (a<math.log(2)).all() and js(p0,p0).abs().max()<1e-13
for i in range(11):
    x=p0[i].detach().exp().numpy();y=q0[i].detach().exp().numpy()
    t=x.argsort()[::-1];x,y=[np.r_[z[t[:100]],z[t[100:]].sum()] for z in (x,y)]
    z=(x+y)/2;ref=(x*np.log(x/z)+y*np.log(y/z)).sum()/2
    assert abs(ref-float(a[i].detach()))<1.e-12
a.sum().backward();assert q.grad is None and p.grad.abs().max()>0
y=[1,1,0,0,0,0,0,0]+[1]*8+[0]*8+[1]+[0]*7
z=sum([group(y[i:i+8]) for i in range(0,32,8)],[]);n=7*32
m=lambda o:torch.tensor(o).repeat_interleave(7)
x=dict(h=torch.randn(n,4096),z=torch.randn(n,256),th=torch.randn(n,4096),tz=torch.randn(n,256)*torch.linspace(.1,3.,n)[:,None],ids=torch.randint(0,256,(n,)),y=m(y).bool(),avail=m([j>=0 for a,j,c in z]),adv=m([a for a,j,c in z]).float())
expected=[(11,0,0),(0,32,0),(0,0,23),(0,19,13),(0,19,13)]
for a,t in zip(arms,expected):
    s,g,d=masks(x,a);assert tuple(int(z.sum())//7 for z in (s,g,d))==t
    state,trace,axes=fit(x,a,2,67)
    assert state['delta'].isfinite().all() and trace[-1]['delta']>0 and state['step']==2
    assert (float(state['ema'].norm())>0)==(t[2]>0)
    if t[2]:assert len(axes)==14
    if a=='srpo':
        state2,tr2,_=fit(x,a,2,512)
        assert trace[0]['ess']<trace[0]['sdpo'] and abs(trace[1]['loss_js']-tr2[1]['loss_js'])<1e-6
        assert float((state2['delta']-state['delta']).norm())<1.e-5
        q,h,w=teacher(x,state['ema'],d,True)
        assert (w[h.argmax()]<w[h.argmin()]) and not q.requires_grad
x['y'].fill_(False);x['avail'].fill_(False);x['adv'].zero_()
for arm in arms:
    st,t,_=fit(x,arm,1)
    assert not st['delta'].any() and t[0]['sdpo']==0
print('PASS 256 routing patterns, order, JS reference, stopgrad, global weighting, chunk invariance, EMA, five optimizers, all fail')
