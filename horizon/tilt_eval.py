"""Paired evaluation. Modify action rows only, in FP32, before native decoding."""
import hashlib, sys
from pathlib import Path
import numpy as np
import torch
import decode_audit
from breadth_eval import complete,kitchen,tasks,bddl
from tilt import small,root as trained,features,slope
from tilt_check import weights,names
from verify import read,save,sha,compare

root=Path('horizon/tilt_eval')
spec=[(k,list(range(109100+100*k,109106+100*k))) for k in range(4)]
expected={s:k for k,seeds in spec for s in seeds}
width=3


def params():
    assert sha(trained/'updates.csv')=='eb0e888ce94e2d1f21d6ffa171f067689fba77bfadd0b2cc0d62f966518b9976'
    assert sha(trained/'verified.csv')=='59640211f1b94db486c5443307a838c61469ff70ccf8c283a1e06f8ddcb3f824'
    heads,meta=weights();rows=read(trained/'verified.csv')
    assert [r['arm'] for r in rows]==names[1:]
    full=torch.zeros(len(names),256,4096);theta=torch.zeros(len(names),7,4096)
    for j,r in enumerate(rows,1):
        a=r['source'];assert r['sha256']==meta[a]['sha256']
        (theta if a in small else full)[j]=float(r['scale'])*heads[a]
    return full,theta


class Hook:
    def __init__(self,theta):
        self.theta=theta.repeat(width,1,1);self.j=0
        self.perm=torch.tensor([a=='permuted' for a in names]*width,device=theta.device)[:,None]

    def __call__(self,module,args,output):
        h,=args;assert h.ndim==2 and h.shape==(width*len(names),4096) and 0<=self.j<7
        out=output.float().clone();z=out[:,31744:32000];p=z.softmax(-1)
        g=torch.where(self.perm,slope(p,True),slope(p))
        alpha=.6*torch.tanh((features(h.float())*self.theta[:,self.j]).sum(-1,keepdim=True))
        z.add_((alpha*g).log1p());self.j+=1
        return out


def preflight():
    full,theta=params();hook=Hook(theta);n=len(names)*width
    for f in root.parent.glob('*/episodes.csv'):
        if f.parent!=root:assert not set(expected)&{int(r['seed']) for r in read(f) if 'seed' in r}
    torch.manual_seed(109300);h=torch.randn(n,4096).bfloat16();z=torch.randn(n,32064).bfloat16()
    for j in range(7):
        out=hook(None,(h,),z)
        for ix in (slice(None,31744),slice(32000,None)):assert torch.equal(out[:,ix],z[:,ix].float())
        for i in range(n):
            a=names[i%len(names)];zz=z[i,31744:32000].double();p=zz.softmax(-1)
            if a in ('base','sft','grpo','grpo_at_ordered'):
                assert torch.equal(zz,out[i,31744:32000].double());continue
            assert not full[i%len(names)].any()
            idx=np.random.default_rng(603291).permutation(256) if a=='permuted' else np.arange(256)
            f=p[idx].cumsum(0);v=h[i].double();t=theta[i%len(names),j].double()
            q=f+.6*torch.tanh(64*(v@t)/v.norm())*(f*f-f)
            ref=torch.diff(q,prepend=q.new_zeros(1))
            torch.testing.assert_close(out[i,31744:32000].double().softmax(-1)[idx],ref,rtol=1e-5,atol=2e-7)
    assert hook.j==7 and len(expected)==24 and n==24
    print('passed per-dimension decoder, all methods and replicas, unchanged base and outside logits')


def run():
    import evaluate as ev
    from collect import Native,OffScreenRenderEnv,file,frame,contact
    from branch import validate_goals
    full,theta=params();w=full.cuda();hook=Hook(theta.cuda());pi=Native()
    ev.names=names;ev.tasks={k:t[1] for k,t in enumerate(tasks)};ev.out=root/'test';ev.cap=520
    ev.out.mkdir(exist_ok=True);path=root/'episodes.csv';rows=read(path) if path.exists() else []
    plan=[(s,a) for s in expected for a in names];n=len(names)*width
    assert len(rows)%n==0 and plan[:len(rows)]==[(int(r['seed']),r['arm']) for r in rows]
    assert set(ev.out.iterdir())=={ev.out/f'{s}_{a}.npz' for s,a in plan[:len(rows)]}
    for r in rows:assert sha(ev.out/f"{r['seed']}_{r['arm']}.npz")==r['sha256']
    native=pi.act
    def act(*args,**kwargs):
        hook.j=0;out=native(*args,**kwargs);assert hook.j==7
        return out
    pi.act=act;handle=pi.lm.lm_head.register_forward_hook(hook)
    try:
        for k,seeds in spec:
            ev.frame,ev.contact=(kitchen.frame,kitchen.contact) if k<2 else (frame,contact)
            for j in range(0,len(seeds),width):
                batch=seeds[j:j+width];es=[]
                if any(int(r['seed'])==batch[0] for r in rows):continue
                try:
                    for _ in range(n):
                        e=OffScreenRenderEnv(bddl_file_name=str(bddl(file.parent,k)),camera_names=['agentview'],camera_widths=256,camera_heights=256,hard_reset=True)
                        es.append(e);e._stage_task=k
                        if k<2:kitchen.object_name(e,k)
                        else:validate_goals(k,e.env.parsed_problem['goal_state'])
                    rows.extend(ev.evaluate(pi,es,k,batch,w));save(path,rows)
                finally:
                    for e in es:e.close()
    finally:handle.remove()
    assert len(rows)==192


def audit(partial):
    params();rows=read(root/'episodes.csv');count=len(rows)//len(names)
    assert count and count%width==0 and (partial or count==24)
    assert [(int(r['seed']),r['arm']) for r in rows]==[(s,a) for s in list(expected)[:count] for a in names]
    assert len({r['initial'] for r in rows})==len({r['layout'] for r in rows})==count
    for f in root.parent.glob('*/episodes.csv'):
        if f.parent==root:continue
        old=read(f)
        for key in ('initial','layout'):assert not {r[key] for r in rows}&{r[key] for r in old if key in r}
    scores={}
    for r in rows:
        s=int(r['seed']);k=expected[s];a=r['arm'];n=int(r['n']);y=int(r['ok'])
        path=root/'test'/f'{s}_{a}.npz';assert sha(path)==r['sha256'] and int(r['task'])==k
        with np.load(path,allow_pickle=False) as x:
            assert 0<n<=520 and (y or n==520) and y==int(x['ok'])==int(x['reward'][-1]>0)
            assert not (x['reward'][:-1]>0).any() and str(x['initial'])==r['initial']
            assert x['logits'].shape==(n,7,256) and np.isfinite(x['logits']).all()
            assert x['pre'].shape==x['post'].shape==(n,8 if k<2 else 11)
            assert x['contact'].shape==(n,1 if k<2 else 2) and np.isin(x['contact'],[0,1]).all()
            assert hashlib.sha256(x['pre'][0,3:9].tobytes()).hexdigest()==r['layout']
            np.testing.assert_array_equal(x['u'],np.random.default_rng(100*s).random((n,7)))
            complete(k,x['pre'][:,-2:],x['post'][:,-2:],y)
            first=tuple(x[t][0] for t in ('states','imagesha','pre','contact'))
            if a=='base':ref=first;ident=(r['initial'],r['layout'])
            assert ident==(r['initial'],r['layout'])
            for v,b in zip(first,ref):np.testing.assert_array_equal(v,b)
        scores[s,a]=y
    decode_audit.panels['tilt_eval']=(109100,names);decode_audit.main('tilt_eval')
    if partial:return
    pairs=[];summary=[]
    for k in [-1,0,1,2,3]:
        groups=[ss for t,ss in spec if k==-1 or t==k]
        for a in names:
            outcomes=[scores[s,a] for ss in groups for s in ss]
            summary.append(dict(task=k,arm=a,n=len(outcomes),ok=sum(outcomes)))
            for b in names:
                if a!=b:pairs.append(dict(task=k,arm=a,reference=b,**compare([[scores[s,a]-scores[s,b] for s in ss] for ss in groups])))
    save(root/'summary.csv',summary);save(root/'pairs.csv',pairs)
    print('verified tilt evaluation',len(rows),summary[:len(names)])


if __name__=='__main__':
    args=sys.argv[1:]
    if args==['--check']:preflight()
    elif args==['--run']:run()
    elif args in (['--audit'],['--audit','--partial']):audit('--partial' in args)
    else:raise ValueError(args)
