"""Matched action-row updates. Complete-pool token denominators, no KL penalty or projection."""
import numpy as np,torch,math,sys,os,time
from pathlib import Path
from original_teacher import root as tr,pool,prepare as routes,read,save,sha,fixed,uuid
root=Path('horizon/original_fit')
arms=['sft','grpo','sdpo','route','srpo']
def prepare():
    root.mkdir(exist_ok=True)
    rows=routes()
    c=read(tr/'cache.csv');assert len(c)==sum(int(r['available']) for r in rows)
    for a,b in zip(c,[r for r in rows if r['available']=='1']):
        assert all(a[k]==b[k] for k in ('seed','rep','sdpo')) and a['frames']==b['n'] and sha(Path(a['file']))==a['sha256']
    files=[tr/k for k in ('source.csv','prompts.csv','routes.csv','cache.csv')]+[Path('horizon')/k for k in ('original_teacher.py','original_fit.py','original_protocol.md')]
    fixed(root/'source.csv',[dict(path=str(f),sha256=sha(f)) for f in files])
    return rows
def load(rows,device):
    n=7*sum(int(r['n']) for r in rows)
    def a(*dims,dtype=torch.float16):return torch.zeros((n,*dims),dtype=dtype,device=device)
    x=dict(h=a(4096),z=a(256),th=a(4096),tz=a(256),adv=a(dtype=torch.float32),y=a(dtype=torch.bool),avail=a(dtype=torch.bool),ids=a(dtype=torch.long))
    i=0
    for r in rows:
        j=i+7*int(r['n'])
        for key,name in [('adv','adv'),('y','ok'),('avail','available')]:x[key][i:j]=float(r[name])
        f=r['seed']+'_'+r['rep']+'.npz'
        with np.load(pool/'raw'/f,allow_pickle=False) as z:
            x['h'][i:j]=torch.from_numpy(z['hidden'].reshape(-1,4096))
            x['z'][i:j]=torch.from_numpy(z['logits'].reshape(-1,256))
            x['ids'][i:j]=torch.from_numpy(z['ids'].reshape(-1)-31744)
            if int(r['available']):
                with np.load(tr/f,allow_pickle=False) as b:
                    assert np.array_equal(z['ids'],b['ids']) and np.array_equal(z['imagesha'],b['hashes'])
                    x['th'][i:j]=torch.from_numpy(b['h'].reshape(-1,4096));x['tz'][i:j]=torch.from_numpy(b['z'].reshape(-1,256))
        i=j
    assert i==n and int(x['ids'].min())>=0 and int(x['ids'].max())<256
    return x
def masks(x,arm):
    y=x['y'];avail=x['avail'];off=torch.zeros_like(y)
    if arm=='sft':return y,off,off
    if arm=='grpo':return off,~off,off
    if arm=='sdpo':return off,off,avail
    assert arm in ('srpo','route')
    d=(~y)&avail
    return off,~d,d
def js(p,q,k=100):
    # Gather student top-k on both sides; the remaining classes form a single event.
    q=q.detach();idx=p.detach().topk(k,dim=-1).indices
    def compress(a):
        tail=a.scatter(1,idx,float('-inf')).logsumexp(1,keepdim=True)
        return torch.cat((a.gather(1,idx),tail),1)
    a,b=compress(p),compress(q)
    m=torch.logaddexp(a,b)-math.log(2.)
    return .5*((a.exp()*(a-m)).sum(1)+(b.exp()*(b-m)).sum(1))
def pick(a,i):return a.gather(1,i[:,None]).squeeze(1)
def terms(p,old,ids,adv,q,weights,s,g,d):
    lp=pick(p,ids);ratio=(lp-pick(old,ids)).clamp(-20.,20.).exp()
    nll=-lp[s].sum()
    pg=-torch.minimum(ratio[g]*adv[g],ratio[g].clamp(.8,1.28)*adv[g]).sum()
    kd=(js(p[d],q)*weights.detach()*ratio[d].detach().clamp_max(2.)).sum() if len(q) else lp.sum()*0.
    return nll,pg,kd
@torch.no_grad()
def teacher(x,ema,d,weighted):
    q=(x['tz'][d].float()+x['th'][d].float()@ema.T).log_softmax(-1)
    h=-(q.exp()*q).sum(1)
    w=(-h).exp() if weighted else torch.ones_like(h)
    if len(w):w=w/w.mean()
    assert not q.requires_grad and not w.requires_grad
    return q,h,w
@torch.no_grad()
def drift(x,w):
    p0=x['z'].float().log_softmax(-1)
    p=(x['z'].float()+x['h'].float()@w.T).log_softmax(-1)
    kl=(p0.exp()*(p0-p)).sum(1)
    nll=-pick(p,x['ids']);ent=-(p.exp()*p).sum(1)
    def avg(y):return float(y.mean()) if y.numel() else ''
    return dict(kl=avg(kl),delta=float(w.norm()),kl_success=avg(kl[x['y']]),kl_failure=avg(kl[~x['y']]),
      nll_success=avg(nll[x['y']]),nll_failure=avg(nll[~x['y']]),student_entropy=avg(ent))
def fit(x,arm,steps=10,chunk=4096):
    device=x['z'].device
    w=torch.zeros(256,4096,device=device,requires_grad=True);ema=torch.zeros_like(w)
    opt=torch.optim.AdamW([w],lr=5e-6,weight_decay=.01)
    s,g,d=masks(x,arm);n=len(s);den=int((s|g|d).sum())
    assert int(s.sum()+g.sum()+d.sum())==den
    if arm in ('grpo','route','srpo'):assert den==n
    old=x['z'].float().log_softmax(-1);trace=[];axes=[]
    for step in range(1,steps+1):
        lr=5e-6*min(1.,step/10);opt.param_groups[0]['lr']=lr;opt.zero_grad(set_to_none=True)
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
                axes.append(dict(arm=arm,step=step,axis=j,H=float(a.mean()),weight=float(b.mean()),mass=float(b.sum())))
        trace.append(dict(arm=arm,step=step,lr=lr,updated=int(den>0),tokens=n,den=den,sft=int(s.sum()),grpo=int(g.sum()),sdpo=len(h),
           loss_sft=float(loss[0]),loss_pg=float(loss[1]),loss_js=float(loss[2]),norm=norm,ema_norm=float(ema.norm()),
           H=float(h.mean()) if len(h) else '',weight_mean=float(wt.mean()) if len(h) else '',ess=float(wt.sum()**2/wt.square().sum()) if len(h) else '',**stats))
        assert math.isfinite(stats['kl']) and math.isfinite(stats['delta']) and stats['kl']>=-1e-6
    return dict(delta=w.detach().cpu(),ema=ema.cpu(),optimizer=opt.state_dict(),step=sum(t['updated'] for t in trace)),trace,axes
def train(rows):
    assert os.environ['CUDA_VISIBLE_DEVICES']==uuid
    x=load(rows,'cuda');table=root/'updates.csv';out=read(table) if table.exists() else []
    assert [r['arm'] for r in out]==arms[:len(out)]
    for arm in arms[len(out):]:
        start=time.monotonic();state,trace,axes=fit(x,arm)
        p=root/(arm+'.pt');tmp=p.with_suffix('.part.pt');assert not p.exists() and not tmp.exists()
        torch.save(state,tmp);tmp.replace(p)
        fixed(root/(arm+'_trace.csv'),trace)
        if axes:fixed(root/(arm+'_axes.csv'),axes)
        a=torch.load(p,map_location='cpu',weights_only=True);assert torch.equal(a['delta'],state['delta'])
        z=drift(x,a['delta'].cuda());assert abs(z['kl']-trace[-1]['kl'])<1e-7
        out.append(dict(arm=arm,path=str(p),sha256=sha(p),trace=sha(root/(arm+'_trace.csv')),step=state['step'],
                       seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated(),**z))
        save(table,out);print('trained',out[-1],flush=True)
def audit(rows):
    records=read(root/'updates.csv');assert [r['arm'] for r in records]==arms
    for r in records:
        arm=r['arm'];p=Path(r['path']);t=root/(arm+'_trace.csv')
        assert sha(p)==r['sha256'] and sha(t)==r['trace']
        a=torch.load(p,map_location='cpu',weights_only=True);trace=read(t)
        assert a['delta'].shape==(256,4096) and torch.isfinite(a['delta']).all() and torch.isfinite(a['ema']).all()
        assert [int(b['step']) for b in trace]==list(range(1,11)) and a['step']==int(r['step'])
        assert abs(float(a['delta'].norm())-float(r['delta']))<1e-4
        for b in trace:
            assert int(b['tokens'])==sum(int(t['n'])*7 for t in rows)
            assert int(b['den'])==sum(int(b[k]) for k in ('sft','grpo','sdpo'))
            if arm in ('route','srpo'):
                assert int(b['sdpo'])==sum(int(t['n'])*7*int(t['sdpo']) for t in rows)
                assert b['tokens']==b['den']
            if int(b['sdpo']):assert abs(float(b['weight_mean'])-1.)<2e-6
    print('verified fit',sha(root/'updates.csv'))
if __name__=='__main__':
    rows=prepare()
    if sys.argv[1:]==['--run']:train(rows)
    elif sys.argv[1:]==['--audit']:audit(rows)
