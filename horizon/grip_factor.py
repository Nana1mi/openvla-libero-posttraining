"""Cross the source of motion and gripper soft labels on identical student histories."""
from pathlib import Path
import os,sys
import torch
from swap_fit import pool,distill,root as swap
from grip_partition import read,save,sha,store,root

folder=root/'factor'
names=['motion_only','grip_only']


def labels(b):
    p,n=b['pos'],b['neg']
    result={'positive':p,'other':n,'motion_only':torch.cat([p[:,:6],n[:,6:]],1),
            'grip_only':torch.cat([n[:,:6],p[:,6:]],1)}
    for name,q in result.items():
        assert torch.equal(q[:,:6],(p if name in ('motion_only','positive') else n)[:,:6])
        assert torch.equal(q[:,6],(p if name in ('grip_only','positive') else n)[:,6])
    return result


def inputs():
    for r in read(swap/'source.csv'):assert sha(Path(r['path']))==r['sha256']
    assert sha(swap/'weights.csv')=='774fa9acbde79711648553880b2f30dec129572a475535386b9cf397a9c074a5'
    b,keys=pool(0);assert len(b['w'])==960
    return b,keys


def fit():
    b,_=inputs();targets=labels(b)
    files=[Path(__file__),swap/'weights.csv',swap/'source.csv']
    store(folder,'source',[dict(path=str(p),sha256=sha(p)) for p in files])
    dst=folder/'weights.csv';rows=read(dst) if dst.exists() else []
    assert [r['arm'] for r in rows]==names[:len(rows)]
    for i,a in enumerate(names):
        path=folder/(a+'.pt');trace=folder/(a+'_train.csv');metrics=folder/(a+'_update.csv')
        if i<len(rows):
            assert sha(path)==rows[i]['sha256'] and sha(trace)==rows[i]['trace'] and sha(metrics)==rows[i]['metrics']
            continue
        assert not any(p.exists() for p in (path,trace,metrics))
        head=distill(b,b['y']>=0,a,folder,teacher=targets[a]);tmp=path.with_suffix('.part')
        torch.save(head,tmp);tmp.replace(path)
        rows.append(dict(arm=a,path=str(path),sha256=sha(path),trace=sha(trace),metrics=sha(metrics)));save(dst,rows)
    print('finished two hybrid fits',sha(dst))


@torch.no_grad()
def verify(b):
    for r in read(folder/'source.csv'):assert sha(Path(r['path']))==r['sha256']
    q=labels(b);w=b['w'].double();w=w/w.sum();h=b['h'].double();z=b['z'].double();old=z.log_softmax(-1)
    def kl(p,r):return float(w@((p.exp()*(p-r)).sum(-1).mean(1)))
    heads={};scales={};stats=[]
    for r in read(swap/'weights.csv')[:2]+read(folder/'weights.csv'):
        f=Path(r['path']);a=r['arm'];trace=f.parent/(a+'_train.csv');metrics=f.parent/(a+'_update.csv')
        assert sha(f)==r['sha256'] and sha(trace)==r['trace'] and sha(metrics)==r['metrics']
        head=torch.load(f,map_location='cpu',weights_only=True).double();rows=read(trace);meta,=read(metrics)
        assert [int(r['step']) for r in rows]==list(range(65)) and int(meta['rows'])==960
        d=h@head.T;alpha=float(meta['scale']);assert 0<alpha<=1
        cur=(z+d).log_softmax(-1);unscaled=(z+d/alpha).log_softmax(-1);target=q[a].double().log_softmax(-1)
        trust=kl(old,cur);init=kl(old,target);end=kl(unscaled,target)
        assert 0<trust<=.006001 and abs(trust-float(meta['kl']))<1e-6
        assert abs(init-float(rows[0]['loss']))<2e-5 and abs(end-float(rows[-1]['loss']))<2e-5
        assert abs(kl(old,unscaled)-float(rows[-1]['kl']))<1e-6
        stats.append(dict(arm=a,initial=init,unscaled=end,deployed=kl(cur,target),kl=trust,scale=alpha,seconds=meta['seconds']))
        heads[a]=head;scales[a]=alpha
    assert list(heads)==['positive','other',*names]
    store(folder,'verified',stats);print(stats)
    return heads,scales


if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1' and torch.get_num_threads()<=2
    assert sys.argv[1:] in (['--fit'],['--verify'])
    if sys.argv[1]=='--fit':fit()
    verify(inputs()[0])
