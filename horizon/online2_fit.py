"""Round two update from each policy's own exact on-policy distribution and optimizer."""
from online2_common import *
from online2_teacher import arm,root as tr,pool,prepare as routes,needed
from original_fit import teacher,masks,terms,pick
import torch,time,math
root=home/arm/'fit'
def prepare():
    root.mkdir(exist_ok=True)
    rows=routes()
    c=read(tr/'cache.csv');required=[r for r in rows if needed(r)]
    assert len(c)==len(required)
    for x,y in zip(c,required):
        assert all(x[k]==y[k] for k in ('seed','rep')) and x['frames']==y['n'] and sha(Path(x['file']))==x['sha256']
    files=[tr/f for f in ('source.csv','routes.csv','cache.csv')]+[fit0/(arm+'.pt'),Path('horizon/online2_fit.py'),Path('horizon/original_fit.py')]
    fixed(root/'source.csv',[dict(path=str(f),sha256=sha(f)) for f in files])
    return rows
def load(rows,device):
    n=7*sum(int(r['n']) for r in rows)
    def a(*dims,dtype=torch.float16):return torch.zeros((n,*dims),dtype=dtype,device=device)
    x=dict(h=a(4096),z=a(256,dtype=torch.float32),behavior=a(256,dtype=torch.float32),th=a(4096),tz=a(256),adv=a(dtype=torch.float32),y=a(dtype=torch.bool),avail=a(dtype=torch.bool),ids=a(dtype=torch.long))
    i=0
    for r in rows:
        j=i+7*int(r['n'])
        for key,name in [('adv','adv'),('y','ok'),('avail','available')]:x[key][i:j]=float(r[name])
        f=r['seed']+'_'+r['rep']+'.npz'
        with np.load(pool/'raw'/f,allow_pickle=False) as z:
            x['h'][i:j]=torch.from_numpy(z['hidden'].reshape(-1,4096))
            x['z'][i:j]=torch.from_numpy(z['logits'].reshape(-1,256))
            x['behavior'][i:j]=torch.from_numpy(z['old'].reshape(-1,256))
            x['ids'][i:j]=torch.from_numpy(z['ids'].reshape(-1)-31744)
            if needed(r):
                with np.load(tr/f,allow_pickle=False) as b:
                    assert np.array_equal(z['ids'],b['ids']) and np.array_equal(z['imagesha'],b['hashes'])
                    x['th'][i:j]=torch.from_numpy(b['h'].reshape(-1,4096));x['tz'][i:j]=torch.from_numpy(b['z'].reshape(-1,256))
        i=j
    assert i==n and int(x['ids'].min())>=0 and int(x['ids'].max())<256
    return x
@torch.no_grad()
def drift(x,w):
    p0=x['z'].float().log_softmax(-1)
    p=(x['z'].float()+x['h'].float()@w.T).log_softmax(-1)
    kl=(p0.exp()*(p0-p)).sum(1)
    nll=-pick(p,x['ids']);ent=-(p.exp()*p).sum(1)
    def avg(y):return float(y.mean()) if y.numel() else ''
    old=x['behavior'].log_softmax(-1)
    return dict(kl_behavior=avg((old.exp()*(old-p)).sum(1)),kl=avg(kl),delta=float(w.norm()),kl_success=avg(kl[x['y']]),kl_failure=avg(kl[~x['y']]),
      nll_success=avg(nll[x['y']]),nll_failure=avg(nll[~x['y']]),student_entropy=avg(ent))
def fit(x,arm,steps=10,chunk=4096):
    device=x['z'].device
    st=parent(arm);start=st['delta'].to(device);w=start.clone().requires_grad_();ema=st['ema'].to(device).clone()
    opt=torch.optim.AdamW([w],lr=5e-6,weight_decay=.01)
    opt.load_state_dict(st['optimizer'])
    s,g,d=masks(x,arm);n=len(s);den=int((s|g|d).sum())
    assert int(s.sum()+g.sum()+d.sum())==den
    if arm in ('grpo','route','srpo'):assert den==n
    old=x['behavior'].log_softmax(-1);trace=[];axes=[]
    assert abs(drift(x,w)['kl_behavior'])<1e-6
    for step in range(1,steps+1):
        lr=5e-6;opt.param_groups[0]['lr']=lr;opt.zero_grad(set_to_none=True)
        q,h,wt=teacher(x,ema,d,arm=='srpo')
        loss=torch.zeros(3,device=device);offset=0
        if den:
            for i in range(0,n,chunk):
                sl=slice(i,min(i+chunk,n));num=int(d[sl].sum());qsl=slice(offset,offset+num)
                p=(x['z'][sl].float()+x['h'][sl].float()@w.T).log_softmax(-1)
                v=torch.stack(terms(p,old[sl],x['ids'][sl],x['adv'][sl],q[qsl],wt[qsl],s[sl],g[sl],d[sl]))/den
                v.sum().backward();loss+=v.detach();offset+=num
            assert offset==len(wt)
            norm=float(torch.nn.utils.clip_grad_norm_([w],1.,error_if_nonfinite=True))
            opt.step()
            if len(q):
                with torch.no_grad():ema.mul_(.95).add_(w,alpha=.05)
        else:norm=0.
        stats=drift(x,w)
        if len(wt):
            assert abs(float(wt.mean())-1)<2e-6
            assert len(h)%7==0
            for j in range(7):
                a=h[j::7];b=wt[j::7]
                axes.append(dict(arm=arm,step=step+10,axis=j,H=float(a.mean()),weight=float(b.mean()),mass=float(b.sum())))
        trace.append(dict(arm=arm,step=step+10,update_norm=float((w.detach()-start).norm()),lr=lr,updated=int(den>0),tokens=n,den=den,sft=int(s.sum()),grpo=int(g.sum()),sdpo=len(h),
           loss_sft=float(loss[0]),loss_pg=float(loss[1]),loss_js=float(loss[2]),norm=norm,ema_norm=float(ema.norm()),
           H=float(h.mean()) if len(h) else '',weight_mean=float(wt.mean()) if len(h) else '',ess=float(wt.sum()**2/wt.square().sum()) if len(h) else '',**stats))
        assert math.isfinite(stats['kl']) and math.isfinite(stats['delta']) and stats['kl']>=-1e-6
    return dict(delta=w.detach().cpu(),ema=ema.cpu(),optimizer=opt.state_dict(),step=10+sum(t['updated'] for t in trace)),trace,axes

def train(rows):
    assert os.environ['CUDA_VISIBLE_DEVICES']==uuid
    if (root/'updates.csv').exists():return audit()
    x=load(rows,'cuda');t=time.monotonic()
    state,trace,axes=fit(x,arm)
    p=root/(arm+'.pt');tmp=p.with_suffix('.part.pt')
    assert not p.exists() and not tmp.exists()
    torch.save(state,tmp);tmp.replace(p)
    fixed(root/'trace.csv',trace)
    if axes:fixed(root/'axes.csv',axes)
    info=dict(path=str(p),sha256=sha(p),trace=sha(root/'trace.csv'),seconds=time.monotonic()-t,
              peak=torch.cuda.max_memory_allocated(),actual_step=state['step'],**trace[-1])
    fixed(root/'updates.csv',[info]);print('trained',info)
def audit():
    info,=read(root/'updates.csv');p=Path(info['path'])
    assert sha(p)==info['sha256'] and sha(root/'trace.csv')==info['trace']
    st=torch.load(p,map_location='cpu',weights_only=True);prev=parent(arm)
    trace=read(root/'trace.csv');assert len(trace)==10
    runs=read(tr/'routes.csv')
    for i,t in enumerate(trace):
        assert int(t['step'])==11+i and float(t['lr'])==5e-6
        total=sum(int(r['n'])*7 for r in runs)
        d=sum(int(r['n'])*7 for r in runs if needed(r))
        s=sum(int(r['n'])*7 for r in runs if arm=='sft' and int(r['ok']))
        g=total-d if arm in ('grpo','route','srpo') else 0
        assert [int(t[k]) for k in ('tokens','sft','grpo','sdpo','den')]==[total,s,g,d,s+g+d]
        assert math.isfinite(float(t['kl_behavior'])) and math.isfinite(float(t['update_norm']))
    assert int(next(iter(st['optimizer']['state'].values()))['step'])==st['step']==10+sum(int(r['updated']) for r in trace)
    assert abs(float((prev['delta']-st['delta']).norm())-float(trace[-1]['update_norm']))<1e-5
    x=load(runs,'cpu');z=drift(x,st['delta'])
    for k in ('kl','kl_behavior','delta'):assert abs(float(info[k])-z[k])<1e-5
    print('verified updated policy',arm,st['step'])
if __name__=='__main__':
    rows=prepare()
    if sys.argv[2]=='--run':train(rows)
    elif sys.argv[2]=='--audit':audit()
    else:assert sys.argv[2]=='--prepare'
