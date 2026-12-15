"""Verify scale controls against their unscaled initial gradients and held trajectories."""
import os,math
from pathlib import Path
import torch,numpy as np
from duration_scale import dest,root,arms,read,sha,fixed,source,batch
from duration_check import check_labels,score,cov,avg


@torch.enable_grad()
def gradient(spec,data,rows,col,record):
    keys={(r['seed'],r['rep']):i for i,r in enumerate(spec)}
    ix=[keys[int(r['seed']),int(r['rep'])] for r in rows]
    b=batch(spec,data,ix,{i:float(t[col]) for i,t in zip(ix,rows)})
    z,h,w=b['z'],b['h'],b['w'];old=z.log_softmax(-1);adv=b['adv'][:,None]
    ids=(b['ids'].long()-31744)[...,None]
    delta=torch.zeros(256,4096,requires_grad=True)
    q=(z+h@(delta.T*1.)).log_softmax(-1)
    trust=(w*(old.exp()*(old-q)).sum(-1).mean(1)).sum()
    ratio=(q.gather(-1,ids)-old.gather(-1,ids)).squeeze(-1).exp()
    loss=-(w*torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).mean(1)).sum()
    (loss+.1*trust).backward()
    g=delta.grad;assert float(g.norm())==float(record['initial_gradient'])
    return g.double()


def weights():
    for r in read(dest/'source.csv'):assert sha(Path(r['path']))==r['sha256']
    summary=read(dest/'updates.csv');assert len(summary)==4
    heads={};labels=read(dest/'labels.csv');old=read(root/'labels.csv')
    assert len(labels)==len(old)==64
    for r,q in zip(labels,old):assert all(r[k]==v for k,v in q.items())
    _,spec,data=source('rehearsal');errors=[]
    for a,ref in zip(arms,('episode','mass')):
        for f in (0,1):
            r,=[t for t in summary if t['name']==f'{a}_{f}']
            b,=[t for t in read(root/'updates.csv') if t['name']==f'{ref}_{f}']
            rows=[t for t in labels if int(t['fold'])==f]
            def total(col):return sum(abs(float(t[col])) for t in rows)
            factor=total('mass')/total('episode') if a=='shrink' else total('episode')/total('mass')
            assert max(abs(float(t[ref])*factor-float(t[a])) for t in rows)<1e-12
            err=float(r['initial_gradient'])/float(b['initial_gradient'])-factor
            print(a,f,'scale',factor,'gradient ratio residual',err)
            g=gradient(spec,data,rows,a,r);base=gradient(spec,data,rows,ref,b)
            ratio_error=float(g.norm()/base.norm())-factor
            vector_error=float((g-factor*base).norm()/g.norm())
            print('promoted residuals',ratio_error,vector_error)
            assert abs(ratio_error)<1e-5 and vector_error<1e-5
            errors.append(dict(arm=a,fold=f,factor=factor,log_error=err,promoted_error=ratio_error,vector_error=vector_error))
            p=dest/r['name']/'delta.pt';trace=p.parent/'grpo_trace.csv'
            assert str(p)==r['path'] and sha(p)==r['sha256'] and sha(trace)==r['trace']
            logs=read(trace);assert [int(t['step']) for t in logs]==list(range(65))
            assert abs(float(logs[0]['loss'])+sum(float(t[a]) for t in rows)/32)<1e-6
            w=torch.load(p,weights_only=True,map_location='cpu')
            assert w.dtype==torch.float32 and w.shape==(256,4096) and torch.isfinite(w).all()
            assert abs(float(w.norm())-float(r['norm']))<1e-6 and 0<float(r['kl'])<=.006001
            heads[a,f]=w.double()
    fixed(dest/'gradients.csv',errors)
    return heads,summary


def summarize(data):
    def value(a):
        sub=[r for r in data if r['arm']==a]
        return avg([r['slope'] for r in sub])/math.sqrt(avg([r['fisher'] for r in sub]))
    e,m,s,t=map(value,('episode','mass','shrink','restore'))
    ratio=(t-e+m-s)/2;scale=(s-e+m-t)/2
    assert abs(ratio+scale-(m-e))<1e-12
    return dict(episode=e,mass=m,shrink=s,restore=t,ratio=ratio,scale=scale,
                ratio_high=t-e,ratio_low=m-s,interaction=m-s-t+e)


@torch.no_grad()
def main():
    episodes,folds=check_labels();heads,index=weights();scores=[];layouts=[];stats=[]
    assert sha(root/'layouts.csv')=='1f0ffd29c9110289b5f815a26a7adfb13a76d3bf794db968bebe0fc2f741dd62'
    for e in episodes:
        p=Path(e['file']);assert sha(p)==e['sha256'];s=int(e['seed']);j=int(e['rep'])
        with np.load(p,allow_pickle=False) as x:
            assert int(x['reward'][-1]>0)==int(e['ok']) and str(x['initial'])==e['initial']
            z=torch.from_numpy(x['logits'][::8]).double();ids=torch.from_numpy(x['ids'][::8]).long()-31744
            h=torch.from_numpy(x['hidden']).double();old=z.log_softmax(-1)
        for (a,f),w in heads.items():
            cur=(z+h@w.T).log_softmax(-1);kl=float((old.exp()*(old-cur)).sum(-1).mean())
            g,v,_=score(z,ids,h,w)
            scores.append(dict(arm=a,fold=f,seed=s,rep=j,task=int(e['task']),ok=int(e['ok']),
                               selected=int(folds[s,j]==f),score=g,fisher=v,kl=kl))
    for r in index:
        a,f=r['name'].split('_');train=[q for q in scores if q['selected'] and q['arm']==a and q['fold']==int(f)]
        assert len(train)==32 and abs(avg([q['kl'] for q in train])-float(r['kl']))<1e-6
    for r in read(root/'layouts.csv'):
        if r['arm'] not in ('episode','mass'):continue
        layouts.append(dict(arm=r['arm'],seed=int(r['seed']),task=int(r['task']),fold=int(r['fold']),
                            slope=float(r['slope']),fisher=float(r['fisher']),kl=float(r['kl'])))
    for a in arms:
        for s in sorted({r['seed'] for r in scores}):
            g=[r for r in scores if r['arm']==a and r['seed']==s and not r['selected']]
            assert len(g)==4 and len({r['fold'] for r in g})==1
            layouts.append(dict(arm=a,seed=s,task=g[0]['task'],fold=g[0]['fold'],slope=cov(g),
                                fisher=avg([r['fisher'] for r in g]),kl=avg([r['kl'] for r in g])))
    assert len(layouts)==64
    for k in (-1,0,1,2,3):
        for mode in (['all'] if k==-1 else ['only','omit']):
            sub=[r for r in layouts if mode=='all' or (r['task']==k)==(mode=='only')]
            row=dict(task=k,split=mode,layouts=len(sub)//4,**summarize(sub));stats.append(row)
            print(k,mode,row['ratio'],row['scale'],row['ratio_high'],row['ratio_low'])
    for name,rows in [('scores',scores),('layouts',layouts),('stats',stats)]:
        p=dest/(name+'.csv');fixed(p,rows);print(name,len(rows),sha(p))


if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1' and torch.get_num_threads()<=2
    main()
