import csv,itertools,json,math
from pathlib import Path
import numpy as np
from reduce import write,read
def load(p):
    with open(p,newline='') as f:
        return [{k:float(v) if k not in ['name','arm','initial','raw_sha','proposal_sha','phase'] and v else v for k,v in r.items()} for r in csv.DictReader(f)]
def mean(rr,k):return np.mean([r[k] for r in rr])
def auc(pos,neg):
    dif=np.subtract.outer(pos,neg);return np.mean((dif>0)+.5*(dif==0))
def ci(a):
    a=np.array(a);rng=np.random.default_rng(867)
    return np.quantile(rng.choice(a,(20000,len(a))).mean(1),[.025,.975]).tolist()
def paired(a):
    a=np.asarray(a);lo,hi=ci(a)
    return dict(n=len(a),delta=a.mean(),lo=lo,hi=hi)
def mechanism(split):
    rows=load(split+'_episodes.csv');chunks=load(split+'_chunks.csv');assert len(rows)==64
    byname={r['name']:[c for c in chunks if c['name']==r['name']] for r in rows}
    for r in rows:
        cs=byname[r['name']]
        for k in ['bw0.05','bw0.2']:r[k]=mean(cs,k)
        for k in ['raw_h','h']:
            for j in range(5):r[k+'_j'+str(j)]=cs[j][k]
        for phase in ['reach','align','close','lift','carry','lower']:
            count=sum(c[phase+'_n'] for c in cs)
            if count:r[phase]=sum(c[phase+'_sum'] for c in cs)/count
    results=[]
    for k in ['raw_h','raw_h_first3','h','h_first3','nll','sample_h','bw0.05','bw0.2']+['raw_h_j'+str(j) for j in range(5)]+['h_j'+str(j) for j in range(5)]+['reach','align','close','lift','carry','lower']:
        success=[r[k] for r in rows if r['ok'] and k in r];failure=[r[k] for r in rows if not r['ok'] and k in r];ds=[];aucs=[]
        for seed in sorted({r['seed'] for r in rows}):
            vs=[[r[k] for r in rows if r['seed']==seed and r['ok']==label and k in r] for label in [0,1]]
            if all(vs):
                ds.append(np.mean(vs[0])-np.mean(vs[1]));aucs.append(auc(*vs))
        if not ds:continue
        perm=np.array(list(itertools.product([-1,1],repeat=len(ds))))@np.array(ds)
        results.append(dict(metric=k,ns=len(success),nf=len(failure),s=np.mean(success),f=np.mean(failure),auc=auc(failure,success),within_auc=np.mean(aucs),**paired(ds),signflip=float((abs(perm)>=abs(sum(ds))-1e-10).mean()),effects=' '.join(f'{v:.6g}' for v in ds)))
    write(split+'_effects.csv',results)
    desc=[]
    for k in ['raw_h','h','sample_h','nll']:
        threshold=np.quantile([r[k] for r in chunks],.90)
        for label in [1,0]:
            subset=[r for r in rows if r['ok']==label];ch=[c[k] for c in chunks if c['ok']==label]
            avg=[r[k] for r in subset];hi=max(subset,key=lambda r:r[k]);lo=min(subset,key=lambda r:r[k]);
            for unit,y in [('episode',avg),('chunk',ch)]:
                desc.append(dict(k=k,ok=label,unit=unit,n=len(y),mean=np.mean(y),median=np.median(y),p90=np.quantile(y,.90),p95=np.quantile(y,.95),maximum=max(y),threshold=threshold,above=np.mean(np.array(y)>threshold),high_example=hi['name'],low_example=lo['name']))
    write(split+'_descriptive.csv',desc)
def compare():
    rows=load('eval_episodes.csv');assert len(rows)==432
    assert len(set(r['initial'] for r in rows))==48
    assert not {r['initial'] for r in rows}&{r['initial'] for r in load('train_episodes.csv')}
    allarms={r['arm'] for r in rows};reports=[];pairs=[]
    cutoff=np.median([r['h'] for r in load('train_episodes.csv')]);
    for lo,hi in [(0,24),(24,48),(0,48)]:
        d={a:{r['seed']:r for r in rows if r['arm']==a and 81400+lo<=r['seed']<81400+hi} for a in sorted(allarms)}
        full={a:b for a,b in d.items() if len(b)==hi-lo}
        for a,b in full.items():
            rr=list(b.values());fail=[r for r in rr if not r['ok']]
            reports.append(dict(start=lo,end=hi,arm=a,success=int(sum(r['ok'] for r in rr)),n=len(rr),rate=mean(rr,'ok'),steps=mean(rr,'steps'),h=mean(rr,'h'),raw=mean(rr,'raw_h'),pmax=mean(rr,'maxp'),inf=mean(rr,'inference'),low_fail=sum(r['h']<cutoff for r in fail),zero_goal=sum(r['final_goals']==0 for r in fail),one_goal=sum(r['final_goals']==1 for r in fail),ever_goal=sum(r['first_goal']!='' for r in rr)))
            for ref in ['E0','E1','E2','EM2','E1_32']:
                if ref not in full or ref==a:continue
                diff=[b[s]['ok']-full[ref][s]['ok'] for s in b];w=diff.count(1);l=diff.count(-1)
                p=min(1.,2*sum(math.comb(w+l,i) for i in range(min(w,l)+1))/2**(w+l))
                pairs.append(dict(start=lo,end=hi,arm=a,ref=ref,wins=w,losses=l,**paired(diff),exact_p=p))
    write('evaluation.csv',reports);write('pairs.csv',pairs)
if __name__=='__main__':
    for split in ['train','warm']:mechanism(split)
    if Path('eval_episodes.csv').exists():compare()
