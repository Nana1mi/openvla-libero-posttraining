"""Cross-fitted success slopes at the frozen policy, only at cached times."""
import os,sys
from pathlib import Path
import numpy as np
import torch
from verify import read,save,sha

root=Path('horizon')
arms=('w2','d2','d4','ws','ds')


def score(z,ids,h,w):
    z=z.double();h=h.double();p=z.softmax(-1)
    d=(h.reshape(-1,4096)@w.T).reshape(z.shape)
    shift=d-(p*d).sum(-1,keepdim=True)
    g=shift.gather(-1,ids[...,None]).squeeze(-1)
    fisher=(p*shift.square()).sum(-1)
    assert (p*shift).sum(-1).abs().max()<1e-10
    def logprob(s):return (z+s*d).log_softmax(-1).gather(-1,ids[...,None]).sum()
    finite=(logprob(.0001)-logprob(-.0001))/.0002
    assert abs(float(finite-g.sum()))<1e-6
    return float(g.sum()),float(fisher.sum()),float(g.mean())


def calc(y,x):
    assert len(x)==len(y)==2
    return .5*(y[0]-y[1])*(x[0]-x[1])


def check():
    # Exhaust variable-length paths: a first-step success ends the episode.
    def paths(t):
        p=1/(1+np.exp(-t));q=1/(1+np.exp(2*t))
        return np.array([p,(1-p)*q,(1-p)*(1-q)])
    y=np.array([1.,1.,0.]);x=np.array([.5,-1.5,.5])
    base=paths(0);assert abs(x@base)<1e-12
    fd=(paths(1e-5)-paths(-1e-5))@y/2e-5
    avg=sum(base[i]*base[j]*calc(y[[i,j]],x[[i,j]]) for i in range(3) for j in range(3))
    assert abs(fd-avg)<1e-9 and abs(avg+.125)<1e-10
    assert abs((base*x*y).sum()-avg)<1e-10
    assert calc([0,0],[5,8])==0 and calc([1,0],[5,8])==-1.5


def load(mode):
    folder=root/'breadth_heads'/mode;old=mode=='rehearsal'
    pool=root/('expand' if old else 'breadth');src=pool/'episodes.csv'
    if old:
        assert sha(src)=='c16b1d7b5bbc901da54eb67d0e230ebfcdb7afa4b2eec3cc0eb57d631e403794'
        assert sha(folder/'updates.csv')=='462082f206b9893f6519f92c848f2bd8d623cd6772aadd92bc12671242290d6c'
        assert sha(folder/'groups.csv')=='2d9d6556e10249647c7adb7a35cf355fd1eccf978474afeb085d4f9f30e80047'
    for r in read(folder/'source.csv'):assert sha(Path(r['path']))==r['sha256']
    design=root/'breadth/design.csv';assert sha(design)=='83a988bd7c8203afc4f3d61f67d210824c00898fb47c65b4babd0dd593714ad7'
    splits={(int(r['seed'])-9000*old,int(r['rep'])):r for r in read(design) if not old or r['block']=='0'}
    episodes=read(src);groups=read(folder/'groups.csv');updates=read(folder/'updates.csv')
    assert len(episodes)==len(splits)==(64 if old else 128)
    key=lambda r:(int(r['seed']),int(r['rep']))
    assert set(map(key,episodes))==set(splits)
    assert [r['name'] for r in updates]==[r['name'] for r in read(folder/'verified.csv')]==[a+'_'+str(f) for a in arms for f in range(2)]
    ws={}
    for r in updates:
        name=r['name'];a,f=name.split('_');path=Path(r['path']);assert sha(path)==r['sha256']
        weights=torch.load(path,map_location='cpu',weights_only=True).double()
        assert weights.shape==(256,4096) and torch.isfinite(weights).all()
        ws[name]=weights
        selected=[g for g in groups if g['arm']==a and g['fold']==f]
        assert len(selected)==len(episodes)//2
        assert set(map(key,selected))=={i for i,r in splits.items() if r['wide' if a[0]=='w' else 'deep']==f}
    scores=[]
    for e in episodes:
        s,j=key(e);p=Path(e['file']);assert sha(p)==e['sha256'] and p==pool/'raw'/f'{s}_{j}.npz'
        d=splits[s,j];assert e['task']==d['task']
        with np.load(p,allow_pickle=False) as data:
            ix=data['idx'];np.testing.assert_array_equal(ix,np.arange(0,int(e['n']),8))
            assert int(data['ok'])==int(e['ok'])==int(data['reward'][-1]>0)
            assert (int(data['seed']),int(data['rep']))==(s,j)
            z=torch.from_numpy(data['logits'][ix]);ids=torch.from_numpy(data['ids'][ix]).long()-31744
            h=torch.from_numpy(data['hidden']);assert h.shape==(len(ix),7,4096)
        for name,w in ws.items():
            a,f=name.split('_');sel=int(d['wide' if a[0]=='w' else 'deep']==f)
            g,v,mean=score(z,ids,h,w)
            scores.append(dict(seed=s,rep=j,task=int(e['task']),arm=a,fold=int(f),pair=int(d['wide']),
                               selected=sel,ok=int(e['ok']),tokens=ids.numel(),score=g,fisher=v,token_mean=mean))
    files=[Path(__file__),src,design,*[folder/(s+'.csv') for s in ('updates','groups','verified')]]
    return scores,[dict(path=str(f),sha256=sha(f)) for f in files]


def summarize(scores):
    pairs=[];stats=[]
    for a in arms:
        for selected in (1,0):
            rows=[r for r in scores if r['selected']==selected and r['arm']==a]
            assert len(rows)==len(scores)//10
            for seed in sorted({r['seed'] for r in rows}):
                for pair in range(2):
                    group=[r for r in rows if r['seed']==seed and r['pair']==pair]
                    assert len(group)==2 and len({r['rep'] for r in group})==2
                    assert group[0]['fold']==group[1]['fold']
                    def values(k):return np.array([r[k] for r in group])
                    y=values('ok');x=values('score');info=values('fisher').mean()
                    slope=calc(y,x);assert abs(slope-((y-y.mean())*x).sum())<1e-8
                    pairs.append(dict(arm=a,selected=selected,seed=seed,task=group[0]['task'],pair=pair,
                                      fold=group[0]['fold'],mixed=int(y[0]!=y[1]),slope=slope,
                                      fisher=info,token_cov=calc(y,values('token_mean'))))
            for k in [-1,0,1,2,3]:
                data=[r for r in pairs if r['arm']==a and r['selected']==selected and (k==-1 or r['task']==k)]
                slopes=[r['slope'] for r in data];fisher=np.mean([r['fisher'] for r in data]);mean=np.mean(slopes)
                rec=dict(arm=a,selected=selected,task=k,layouts=len(data)//2,pairs=len(data),
                         mixed=sum(r['mixed'] for r in data),pos=sum(t>0 for t in slopes),neg=sum(t<0 for t in slopes),
                         slope=mean,rms_fisher=np.sqrt(fisher),normalized=mean/np.sqrt(fisher),
                         token_cov=np.mean([r['token_cov'] for r in data]))
                stats.append(rec)
                if k==-1:print(a,selected,rec['mixed'],rec['pos'],rec['neg'],round(mean,5),round(rec['normalized'],5),flush=True)
    return pairs,stats


if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1' and torch.get_num_threads()<=2
    assert sys.argv[1:] in (['rehearsal'],['new']);check()
    mode=sys.argv[1];out=root/'held_direction'/mode;out.mkdir(parents=True,exist_ok=True)
    scores,source=load(mode);pairs,stats=summarize(scores)
    for name,data in [('source',source),('scores',scores),('pairs',pairs),('stats',stats)]:
        path=out/(name+'.csv')
        if path.exists():assert read(path)==[{k:str(v) for k,v in r.items()} for r in data]
        else:save(path,data)
        print(name,len(data),sha(path))
