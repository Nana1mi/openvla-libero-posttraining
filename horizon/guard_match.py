"""Match mean cumulative KL on unused replicas of the two replay layouts."""
from pathlib import Path
import torch
import numpy as np
from verify import read,save,sha
from path_support import histories
from prefix_guard import root,fit,arms

names=['base','sft','fwd','matched',*arms]
sources=[(root/'updates.csv','a37de55bc7f10a798fb4f624f8e365a6fdf4d63e7bdacfad6466a6bd9c30a963'),
         (Path('horizon/eight/weights.csv'),'fe1faa03a53c970a33ee789474451495af07f6f4cf799602f632c168f60c3501')]

def locked():
    meta={};heads={}
    for path,stamp in sources:
        assert sha(path)==stamp
        for r in read(path):
            if r['arm'] not in (*arms,'orig_fwd','orig_sft'):continue
            a=r['arm'].removeprefix('orig_');f=Path(r['path']);assert sha(f)==r['sha256'] and a not in heads
            heads[a]=torch.load(f,map_location='cpu',weights_only=True)
            meta[a]=dict(arm=a,path=str(f),sha256=sha(f))
    assert set(heads)==set(names)-{'base','matched'}
    return heads,meta

@torch.no_grad()
def main():
    assert not (root/'weights.csv').exists()
    heads,meta=locked();parts=[]
    for s,i,h,p,ids,stop,hit,y in histories():
        if (s,i) in fit:continue
        q=(p+(h@heads['kl'].T).double()).log_softmax(-1)
        parts.append((s,i,p,p.exp(),(h@heads['fwd'].T).double(),float((p.exp()*(p-q)).sum())))
    same=[r for r in parts if r[0]%2==0];assert len(parts)==30 and len(same)==14
    def cost(r,v):
        _,_,p,prob,dz,_=r
        return float((prob*(p-(p+v*dz).log_softmax(-1))).sum())
    def avg(v):return np.mean([cost(r,v) for r in same])
    target=np.mean([r[-1] for r in same]);assert 0<target<avg(1.)
    lo,hi=0.,1.
    for _ in range(23):
        mid=(lo+hi)/2
        if avg(mid)>target:hi=mid
        else:lo=mid
    assert abs(avg(lo)-target)<1e-6;w=heads['fwd']*lo
    f=root/'ck/matched.pt';assert not f.exists();tmp=f.with_suffix('.part');torch.save(w,tmp);tmp.replace(f)
    meta['matched']=dict(arm='matched',path=str(f),sha256=sha(f))
    rows=[dict(seed=r[0],rep=r[1],split='check' if r[0]%2 else 'calibrate',scale=lo,
               kl=r[-1],fwd=cost(r,1.),matched=cost(r,lo)) for r in parts]
    for tag in ('calibrate','check'):
        print(tag,'scale',lo,*(np.mean([r[k] for r in rows if r['split']==tag]) for k in ('kl','fwd','matched')))
    save(root/'matched.csv',rows);save(root/'weights.csv',[meta[a] for a in names[1:]])
    print('weights',sha(root/'weights.csv'),'matched',sha(root/'matched.csv'))

if __name__=='__main__':main()
