"""Independent cross-pool audit at fixed prefixes. No rollout outcomes from test panels."""
import sys,os,math,fcntl
from pathlib import Path
import torch
import numpy as np
from verify import read,save,sha
from direction_check import avg,cov
from held_direction import score
from pairing_fit import fixed

root=Path('horizon/sign_split')
pools={'rehearsal':root.parent/'expand','new':root.parent/'breadth'}
arms=['fail','win','d4','ds']
fields=['H','dH','motion','grip_token','binary','logp_change','kl']
def key(e):return (e['seed'],e['rep'])
def load(mode):
    folder=root/mode; ctrl=root.parent/'breadth_heads'/mode
    for d in [folder,ctrl]:
        for r in read(d/'source.csv'):assert sha(Path(r['path']))==r['sha256']
    rows=read(folder/'labels.csv');episodes=read(pools[mode]/'episodes.csv')
    bykey={key(r):r for r in rows}
    labels=[r for r in read(ctrl/'groups.csv') if r['arm']=='d4']
    assert len(rows)==len(episodes)==len(labels)==len(bykey)
    for r in labels:
        q=bykey[key(r)]
        assert q['fold']==r['fold'] and q['ok']==r['y'] and q['task']==r['task']
        a=float(r['adv'])
        assert float(q['win'])==a+abs(a) and float(q['fail'])==a-abs(a)
    entries=read(folder/'updates.csv')+[r for r in read(ctrl/'updates.csv') if r['name'].split('_')[0] in ('d4','ds')]
    heads={}
    for r in entries:
        name=r['name'];a,f=name.split('_')
        p=Path(r['path']);assert sha(p)==r['sha256']
        trace=(p.parent if a in ('fail','win') else ctrl/name)/(r['arm']+'_trace.csv')
        assert sha(trace)==r['trace'] and [int(x['step']) for x in read(trace)]==list(range(65))
        if a in ('fail','win'):
            group=[q for q in rows if q['fold']==f]
            assert int(r['used'])==sum(float(q[a])!=0 for q in group)
            assert abs(sum(abs(float(q[a]))-abs(float(q['adv'])) for q in group))<1e-10
        w=torch.load(p,weights_only=True,map_location='cpu')
        assert w.shape==(256,4096) and torch.isfinite(w).all() and abs(float(w.norm())-float(r['norm']))<1e-6
        assert 0<float(r['kl'])<=.006001
        heads[a,f]=w.double(),float(r['kl'])
    assert set(heads)=={(a,f) for a in arms for f in '01'}
    return heads,bykey

def binary(lp):
    prob=lp[:,6].exp()
    p=torch.stack([prob[:,:65].sum(-1),prob[:,65:].sum(-1)])
    assert (p.sum(0)-1).abs().max()<1e-12
    return -(p*p.clamp(min=1e-300).log()).sum(0).mean()

def metrics(z,ids,h,w):
    lp=z.log_softmax(-1);d=h@w.T;lq=(z+d).log_softmax(-1)
    p=lp.exp();base=-(p*lp).sum(-1)
    dh=-(lq.exp()*lq).sum(-1)-base
    pick=lambda m:m.gather(-1,ids[...,None]).squeeze(-1)
    grad=d-(p*d).sum(-1,keepdim=True)
    return dict(H=float(base.mean()),dH=float(dh.mean()),motion=float(dh[:,:6].mean()),grip_token=float(dh[:,6].mean()),
                binary=float(binary(lq)-binary(lp)),logp_change=float(pick(lq-lp).mean()),kl=float((p*(lp-lq)).sum(-1).mean()),
                score=float(pick(grad).sum()),fisher=float((p*grad.square()).sum()))

def summarize(rows):
    layouts=[];summary=[];directions=[]
    for panel in ['seen','cross']:
        for a in arms:
            group=[r for r in rows if r['arm']==a and r['panel']==panel]
            for s in sorted({r['seed'] for r in group}):
                sub=[r for r in group if r['seed']==s];k=sub[0]['task']
                assert len(sub)==(4 if panel=='seen' else 8)
                folds=sorted({r['fold'] for r in sub})
                blocks=[[r for r in sub if r['fold']==f] for f in folds]
                assert all([r['rep'] for r in b]==list('0123') for b in blocks)
                directions.append(dict(panel=panel,arm=a,task=k,seed=s,slope=avg([cov(b) for b in blocks]),fisher=avg([r['fisher'] for r in sub])))
                for y in [0,1]:
                    part=[r for r in sub if r['ok']==y]
                    if part:layouts.append(dict(panel=panel,arm=a,task=k,seed=s,ok=y,mixed=int(len(part)!=len(sub)),episodes=len(part)//len(folds),
                                              **{m:avg([r[m] for r in part]) for m in fields}))
            for y in [0,1]:
                for subset in ['all','mixed']:
                    items=[r for r in layouts if r['panel']==panel and r['arm']==a and r['ok']==y and (subset=='all' or r['mixed'])]
                    for split,t in [('all',-1)]+[(op,k) for op in ('only','omit') for k in range(4)]:
                        sub=[r for r in items if split=='all' or (r['task']==t)==(split=='only')]
                        if not sub:continue
                        summary.append(dict(panel=panel,arm=a,ok=y,subset=subset,split=split,task=t,layouts=len(sub),episodes=sum(r['episodes'] for r in sub),
                                negative=sum(r['dH']<0 for r in sub),**{m:avg([r[m] for r in sub]) for m in fields}))
    slopes=[]
    for a in arms:
        for k in [-1,0,1,2,3]:
            rows0=[r for r in directions if r['arm']==a and r['panel']=='cross' and (k==-1 or r['task']==k)]
            g=avg([r['slope'] for r in rows0]);v=avg([r['fisher'] for r in rows0])
            slopes.append(dict(arm=a,task=k,n=len(rows0),cov=g,fisher=v,normalized=g/math.sqrt(v)))
    return layouts,summary,directions,slopes

@torch.no_grad()
def audit(mode):
    heads,bykey=load(mode);rows=[];seen=set()
    for name,pool in pools.items():
        panel='seen' if name==mode else 'cross'
        es=read(pool/'episodes.csv')
        assert len(es)==(64 if name=='rehearsal' else 128)
        assert len({e['initial'] for e in es})==len(es)//4
        assert seen.isdisjoint(e['initial'] for e in es)
        seen.update(e['initial'] for e in es)
        for i,e in enumerate(es):
            p=Path(e['file']);assert sha(p)==e['sha256']
            assert p==pool/'raw'/(e['seed']+'_'+e['rep']+'.npz')
            with np.load(p,allow_pickle=False) as x:
                ix=x['idx'];np.testing.assert_array_equal(ix,np.arange(0,int(e['n']),8))
                assert str(x['initial'])==e['initial'] and int(x['reward'][-1]>0)==int(e['ok'])
                z=torch.from_numpy(x['logits'][ix]).double()
                ids=torch.from_numpy(x['ids'][ix]).long()-31744
                h=torch.from_numpy(x['hidden']).double()
                assert (np.where(ids[:,6].numpy()<65,-1,1)==x['actions'][ix,6]).all()
            for (a,f),(w,_) in heads.items():
                if panel=='seen' and bykey[key(e)]['fold']!=f:continue
                r=metrics(z,ids,h,w)
                if not i:
                    u,v,_=score(z,ids,h,w)
                    assert abs(u-r['score'])<1e-8 and abs(v-r['fisher'])<1e-8
                    assert all(metrics(z,ids,h,0*w)[m]==0 for m in fields[1:])
                assert all(math.isfinite(x) for x in r.values())
                assert abs(7*r['dH']-6*r['motion']-r['grip_token'])<1e-10
                rows.append(dict(panel=panel,arm=a,fold=f,seed=e['seed'],rep=e['rep'],task=int(e['task']),ok=int(e['ok']),**r))
    for (a,f),(_,kl) in heads.items():
        x=[r['kl'] for r in rows if r['panel']=='seen' and r['arm']==a and r['fold']==f]
        assert abs(avg(x)-kl)<1e-6,(a,f,avg(x),kl)
    dest=root/mode
    layouts,summary,directions,slopes=summarize(rows)
    for filename,items in [('metrics',rows),('layout',layouts),('summary',summary),('covariance',directions),('slopes',slopes)]:
        path=dest/(filename+'.csv');fixed(path,items);print(mode,filename,len(items),sha(path))
    for r in summary:
        if r['arm']=='fail' and not r['ok'] and r['split']=='all':print(r)
    print('verified audit',mode)

if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1' and torch.get_num_threads()<=2 and sys.argv[1] in pools
    lock=(root/'.audit.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    audit(sys.argv[1])
