import numpy as np
from pathlib import Path
from reduce import read,write,discrete
from stats import load,auc,ci
def collect():
    out=[]
    for path in sorted(Path('data').glob('E0_*.json')):
        r=read(path);frames=r['frames'];initial=np.array(frames[0]['pos'])[:,2]
        poses=np.array([f['pos'] for f in frames]);ee=np.array([f['ee'] for f in frames]);pred=np.array([f['pred'] for f in frames])
        with np.load('raw/'+r['name']+'.npz') as z:
            for j,c in enumerate(r['ch']):
                k=50*j;lim=min(k+50,r['steps']);dist=np.linalg.norm(ee[k]-poses[k],axis=1)
                lift=poses[:k+1,:,2]-initial;peak=lift.max();high=lift[-1].max()
                a=z[f'{j}_a'];h=discrete(a,np.ones(8)/8,.1).mean()
                out.append(dict(name=r['name'],seed=r['seed'],rep=r['rep'],j=j,ok=r['ok'],h=h,selector=c['h'],max_lift=peak,now_lift=high,ever=int(peak>.03),holding=int(high>.03),already=int(pred[k].sum()),near=float(dist.min()),future_gain=int(pred[k+1:lim+1].sum(1).max()>pred[k].sum())))
    write('progress.csv',out)
def intervals(f,s):
    rng=np.random.default_rng(567);f=np.asarray(f);s=np.asarray(s)
    m=(np.subtract.outer(f,s)>0).astype(float)+.5*np.equal.outer(f,s)
    ix=rng.integers(len(f),size=(5000,len(f),1));iy=rng.integers(len(s),size=(5000,1,len(s)))
    return np.quantile(m[ix,iy].mean((1,2)),[.025,.975])
def summarize():
    rows=load('progress.csv');results=[]
    for split in ['train','test']:
        use=[r for r in rows if (r['seed']<81400)==(split=='train')]
        for j in range(5):
            subset=[r for r in use if r['j']==j]
            for group,key in [('all','h'),('all','selector'),('ever0','h'),('ever1','h'),('holding0','h'),('holding1','h'),('already0','h'),('already1','h')]:
                sample=[r for r in subset if group=='all' or r[group[:-1]]==int(group[-1])]
                s=[r[key] for r in sample if r['ok']];f=[r[key] for r in sample if not r['ok']]
                good=bool(s and f);lo,hi=intervals(f,s) if good and split=='test' else ('','')
                results.append(dict(split=split,j=j,group=group,key=key,ns=len(s),nf=len(f),s=np.mean(s) if s else '',f=np.mean(f) if f else '',auc=auc(f,s) if good else '',lo=lo,hi=hi))
    write('progress_effects.csv',results)
    if Path('eval_episodes.csv').exists():
        test=[r for r in load('eval_episodes.csv') if r['arm']=='E0'];assert len(test)==48
        for key in ['raw_h','raw_h_first3','h','h_first3','nll']:
            s=[r[key] for r in test if r['ok']];f=[r[key] for r in test if not r['ok']]
            print(key,len(s),len(f),np.mean(s),np.mean(f),auc(f,s),intervals(f,s))
if __name__=='__main__':
    if Path('data').is_dir():collect()
    summarize()
