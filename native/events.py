from pathlib import Path
import csv,numpy as np
from audit import auc
root=Path(__file__).parent
rows=list(csv.DictReader((root/'base_episodes.csv').open()))
steps={}
for r in csv.DictReader((root/'base_steps.csv').open()):steps.setdefault((r['seed'],r['rep']),[]).append(r)
out=[]
for name,start,stop in [('before',-30,0),('after',0,30),('second30',30,60),('second60',60,90)]:
    for k in ['H','binary']:
        tmp=[]
        for r in rows:
            seq=steps[r['seed'],r['rep']];g=int(r['first_goal']);a=g+start;b=g+stop
            if a<0 or b>len(seq):continue
            tmp.append((r['seed'],int(r['ok']),np.mean([float(s[k]) for s in seq[a:b]])))
        good,bad=[[v for s,ok,v in tmp if ok==j] for j in (1,0)];diff=[]
        for seed in sorted(set(s for s,_,_ in tmp)):
            p,n=[[v for s,ok,v in tmp if ok==j and s==seed] for j in (1,0)]
            if p and n:diff.append(np.mean(n)-np.mean(p))
        out.append(dict(key=k,window=name,ns=len(good),nf=len(bad),s=np.mean(good),f=np.mean(bad),auc=auc(bad,good),paired=np.mean(diff),groups=len(diff)))
with (root/'events.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
