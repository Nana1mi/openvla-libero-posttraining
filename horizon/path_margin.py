"""Check forward teacher specificity and positive-rescaling invariance on fixed prefixes."""
from path_external import out,load_heads,pool,read,store,sha
import torch
import os


@torch.no_grad()
def run():
    src=out/'layouts.csv'
    assert sha(src)=='d3f8a563489463a55746e3715b2e119615ada225b1d9682394ba2596572c474c'
    table=[r for r in read(src) if r['pool']=='probe'];assert len(table)==56
    b,_=pool(1);heads=load_heads();rows=[];summary=[]
    for s in sorted(b['seed'].unique().tolist()):
        ix=b['seed']==s;h=b['h'][ix].double();z=b['z'][ix].double();rep=b['rep'][ix]
        w=1/torch.bincount(rep)[rep].double()/6;assert abs(float(w.sum())-1)<1e-12
        a,c=[b[k][ix].double().log_softmax(-1) for k in ('pos','neg')]
        old=z.log_softmax(-1)
        def kl(p,q):return float(w@((p.exp()*(p-q)).sum(-1).mean(-1)))
        for name,head in heads.items():
            ref,=[r for r in table if int(r['seed'])==s and r['arm']==name]
            delta=h@head.T
            linear=float(w@(((a.exp()-c.exp())*delta).sum(-1).mean(-1)))
            assert abs(linear-float(ref['margin']))<1e-11
            for scale in (0.,.25,1.):
                cur=(z+delta*scale).log_softmax(-1)
                pos=kl(a,old)-kl(a,cur);neg=kl(c,old)-kl(c,cur)
                assert abs(pos-neg-scale*linear)<1e-11
                if scale==1.:
                    assert abs(pos-float(ref['positive']))<1e-11 and abs(neg-float(ref['alternative']))<1e-11
                rows.append(dict(arm=name,task=int(ref['task']),seed=s,scale=scale,positive=pos,other=neg,margin=pos-neg,kl=kl(old,cur)))
    for name in heads:
        for task in (-1,0,1):
            sub=[r for r in rows if r['scale']==1 and r['arm']==name and (task==-1 or r['task']==task)]
            n=len(sub);assert n==(8 if task==-1 else 4)
            v=[r['margin'] for r in sub];loo=[(sum(v)-x)/(n-1) for x in v]
            row=dict(arm=name,task=task,layouts=n,positive=sum(x>0 for x in v),mean=sum(v)/n,
                     min_delete=min(loo),max_delete=max(loo))
            if task==-1:print(row)
            summary.append(row)
    store(out,'scale_check',rows);store(out,'delete_one',summary)


if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1' and torch.get_num_threads()<=2
    run()
