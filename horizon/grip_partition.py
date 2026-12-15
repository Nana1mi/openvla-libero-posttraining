"""Separate binary simulator decisions from variation within an action alias class."""
import os,sys
from pathlib import Path
import torch
import numpy as np
from verify import read,save,sha
from draw_check import commands,decode,cfg

root=Path('horizon/grip_partition')
cuts=(slice(0,65),slice(65,256))


def binary(logp):
    assert logp.shape[-1]==256 and logp.dtype==torch.float64
    return torch.stack([logp[...,ix].logsumexp(-1) for ix in cuts],-1)


def decomposition(q,p):
    def kl(a,b):return (a.exp()*(a-b)).sum(-1)
    q=q.double().log_softmax(-1);p=p.double().log_softmax(-1)
    u,v=binary(q),binary(p);coarse=kl(u,v);fine=kl(q,p)
    within=sum(u[...,i].exp()*kl(q[...,ix]-u[...,i:i+1],p[...,ix]-v[...,i:i+1]) for i,ix in enumerate(cuts))
    assert min(float(t.min()) for t in (within,coarse,fine))>-1e-12
    torch.testing.assert_close(fine,coarse+within,atol=1e-11,rtol=0)
    tv=.5*(q.exp()-p.exp()).abs().sum(-1);change=u[...,0].exp()-v[...,0].exp()
    assert (change.abs()<=tv+1e-12).all()
    return dict(token=fine,command=coarse,within=within,tv=tv,command_tv=change.abs(),change=change,
                flip=((u.argmax(-1)!=v.argmax(-1))).double())


def check():
    ids=np.tile(np.arange(31744,32000)[:,None],(1,7))
    actions=decode(ids,cfg);commands(ids,actions)
    np.testing.assert_array_equal(actions[:,6],np.where(np.arange(256)<65,-1.,1.))
    x=torch.zeros(3,256,dtype=torch.float64);y=x.clone()
    x[0,0]=7;y[0,1]=7;y[1,:65]=4
    results=decomposition(x,y)
    assert results['token'][0]>1 and abs(float(results['command'][0]))<1e-12
    assert results['command'][1]>1 and abs(float(results['within'][1]))<1e-12
    assert all(abs(float(v[2]))<1e-12 for v in results.values())
    print('checked all 256 commands and alias-only, switch-only, null controls')


def store(folder,name,data):
    folder.mkdir(exist_ok=True,parents=True);path=folder/(name+'.csv')
    if path.exists():assert read(path)==[{k:str(v) for k,v in r.items()} for r in data]
    else:save(path,data)
    print(name,len(data),sha(path))


@torch.no_grad()
def historical():
    from swap_fit import pool,sets
    index=Path('horizon/swap/weights.csv');heads={}
    for row in read(index):
        ck=Path(row['path']);assert sha(ck)==row['sha256']
        heads[row['arm']]=torch.load(ck,weights_only=True,map_location='cpu').double()
    assert list(heads)==['positive','other','common','residual']
    entries=[];summary=[];seen=set()
    for i,(tag,folder,stamp) in enumerate(sets):
        b,keys=pool(i);assert seen.isdisjoint(keys);seen.update(keys)
        base=b['z'][:,6].double();pos=b['pos'][:,6].double();neg=b['neg'][:,6].double()
        students={k:base+b['h'][:,6].double()@v.T for k,v in heads.items()}
        anchors=[('positive','base',pos,base),('other','base',neg,base),('positive','other',pos,neg)]
        anchors.extend(('positive','student_'+k,pos,z) for k,z in students.items())
        anchors.extend([('student_positive','student_other',students['positive'],students['other'])])
        for target,ref,q,p in anchors:
            stats=decomposition(q,p);part=[]
            for seed in sorted(b['seed'].unique().tolist()):
                for rep in range(6):
                    ix=(b['seed']==seed)&(b['rep']==rep);assert ix.any()
                    y=b['y'][ix].unique();assert len(y)==1
                    part.append(dict(pool=tag,target=target,ref=ref,seed=seed,rep=rep,y=int(y.item()),frames=int(ix.sum()),
                                     **{k:float(t[ix].mean()) for k,t in stats.items()}))
            assert len(part)==48 and sum(r['frames'] for r in part)==(960 if i==0 else 1135)
            entries.extend(part)
            result=dict(pool=tag,target=target,ref=ref,**{k:np.mean([r[k] for r in part]) for k in stats})
            result['command_share']=result['command']/result['token']
            summary.append(result)
            print(tag,target,ref,*(round(result[k],7) for k in ('token','command','command_share','command_tv','flip')))
    files=[Path(__file__),index,*[p/'manifest.csv' for _,p,_ in sets],Path('native/model/config.json')]
    store(root,'source',[dict(path=str(p),sha256=sha(p)) for p in files])
    store(root,'continuations',entries);store(root,'historical',summary)


if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1' and torch.get_num_threads()<=2
    assert sys.argv[1:] in (['--check'],['--historical']);check()
    if sys.argv[1]=='--historical':historical()
