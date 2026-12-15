"""Absolute prompt agreement, paired response to swapping prompts and gradient audit."""
from pathlib import Path
import os
import numpy as np
import torch
from verify import read,save,sha
from swap_fit import arms,root,pool


def weights():
    for r in read(root/'source.csv'):assert sha(Path(r['path']))==r['sha256']
    rows=read(root/'weights.csv');assert [r['arm'] for r in rows]==arms
    heads={}
    for r in rows:
        a=r['arm'];p=Path(r['path']);assert p==root/(a+'.pt') and sha(p)==r['sha256']
        t=root/f'{a}_train.csv';u=root/f'{a}_update.csv'
        assert sha(t)==r['trace'] and sha(u)==r['metrics']
        assert [int(x['step']) for x in read(t)]==list(range(65))
        info,=read(u);assert int(info['rows'])==960 and int(info['updates'])==64
        head=torch.load(p,map_location='cpu',weights_only=True)
        assert head.shape==(256,4096) and torch.isfinite(head).all() and not head.requires_grad
        heads[a]=head.double()
    return heads


def gradient(lp,q,h,w):
    d=lp-q;g=lp.exp()*(d-(lp.exp()*d).sum(-1,keepdim=True))
    return (w[:,None,None]*g/7).flatten(0,1).T@h.flatten(0,1)


def cosine(a,b):return float((a*b).sum()/(a.norm()*b.norm()))


@torch.no_grad()
def run():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1' and torch.get_num_threads()<=2
    heads=weights();records=[];summary=[];directions=[]
    for i,tag in enumerate(('fit','probe')):
        b,keys=pool(i);h=b['h'].double();w=b['w'].double();w/=w.sum()
        if not i:seen=keys
        else:assert seen.isdisjoint(keys)
        old=b['z'].double().log_softmax(-1);p=b['pos'].double().log_softmax(-1);n=b['neg'].double().log_softmax(-1)
        q=dict(positive=p,other=n,common=((p+n)/2).log_softmax(-1),residual=(old+.5*(p-n)).log_softmax(-1))
        div=lambda l,r:(l.exp()*(l-r)).sum(-1).mean(1)
        if not i:
            g={a:gradient(old,v,h,w) for a,v in q.items()}
            torch.testing.assert_close(g['common'],(g['positive']+g['other'])/2,atol=1e-10,rtol=1e-9)
            torch.testing.assert_close(g['residual'],(g['positive']-g['other'])/2,atol=1e-10,rtol=1e-9)
            for a in arms:
                t=read(root/f'{a}_train.csv');assert abs(float(w@div(old,q[a]))-float(t[0]['loss']))<1e-5
                directions.append(dict(arm=a,initial_norm=float(g[a].norm()),gradient_cos=cosine(g[a],g['positive']),
                                       delta_cos=cosine(heads[a],heads['positive'])))
        lp={a:(old+h@v.T).log_softmax(-1) for a,v in heads.items()}
        values={}
        for a,cur in lp.items():
            movement=div(old,cur);gp=div(old,p)-div(cur,p);gn=div(old,n)-div(cur,n)
            if not i:
                info,=read(root/f'{a}_update.csv');assert abs(float(w@movement)-float(info['kl']))<1e-6
                assert 0<float(w@movement)<=.006001
            values[a]=dict(drift=movement,gain_p=gp,gain_n=gn,preference=gp-gn,
                           tv_to_positive=.5*(cur.exp()-lp['positive'].exp()).abs().sum(-1).mean(1))
        response=((lp['positive'].exp()-lp['other'].exp())*(p-n)).sum(-1).mean(1)
        torch.testing.assert_close(response,values['positive']['preference']-values['other']['preference'],atol=1e-10,rtol=1e-9)
        for s in b['seed'].unique():
            ix=b['seed']==s;v=w[ix]/w[ix].sum()
            for a in arms:
                records.append(dict(pool=tag,seed=int(s),arm=a,**{k:float(v@x[ix]) for k,x in values[a].items()},
                                    swap_response=float(v@response[ix])))
        for a in arms:
            use=[r for r in records if r['pool']==tag and r['arm']==a];assert len(use)==8
            summary.append(dict(pool=tag,arm=a,**{k:float(np.mean([r[k] for r in use])) for k in [*values[a],'swap_response']},
                                pref_positive=sum(r['preference']>0 for r in use),swap_positive=sum(r['swap_response']>0 for r in use)))
            print(summary[-1])
    for name,rows in [('by_layout',records),('summary',summary),('directions',directions)]:
        p=root/(name+'.csv')
        if p.exists():assert read(p)==[{k:str(v) for k,v in r.items()} for r in rows]
        else:save(p,rows)
    print('verified swap',sha(root/'summary.csv'))


if __name__=='__main__':run()
