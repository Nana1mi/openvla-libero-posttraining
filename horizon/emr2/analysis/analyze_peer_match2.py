import numpy as np, csv
from pathlib import Path
root=Path(__file__).resolve().parents[1] / 'pools'
def rd(p):
    with open(p) as f: return list(csv.DictReader(f))
for name in ['p1B_all']:
    rows=rd(root/name/'episodes.csv')
    # group by seed
    by={}
    for r in rows: by.setdefault(r['seed'],[]).append(r)
    allrows=[]
    for seed,rr in sorted(by.items()):
        eps=[]
        for r in rr:
            with np.load(r['file'],allow_pickle=False) as z:
                eps.append(dict(rep=int(r['rep']),ok=int(r['ok']),states=z['states'],actions=z['actions'],ids=z['ids'],pre=z['pre'],post=z['post']))
        succ=[e for e in eps if e['ok']]; fail=[e for e in eps if not e['ok']]
        if not fail or not succ:
            print(name, 'seed', seed, 'succ', len(succ), 'fail', len(fail), 'skip'); continue
        allq=np.concatenate([e['states'][:,1:] for e in succ])
        mu=allq.mean(0); sd=allq.std(0); keep=sd>0.02; sd=sd[keep]
        sframes=[]
        for j,e in enumerate(succ):
            q=(e['states'][:,1:][:,keep]-mu[keep])/sd
            for t in range(len(q)): sframes.append((j,t,q[t],e['pre'][t],e['actions'][t],e['ids'][t]))
        # organize by pre pattern key
        byp={}
        for f in sframes:
            key=tuple(f[3]); byp.setdefault(key,[]).append(f)
        for e in fail:
            q=(e['states'][:,1:][:,keep]-mu[keep])/sd
            for t in np.arange(0,len(q),10):
                key=tuple(e['pre'][t])
                cand=byp.get(key,[])
                if not cand:
                    allrows.append(dict(seed=seed,rep=e['rep'],t=int(t),d=np.inf,agree=np.nan,grip=np.nan)); continue
                C=np.stack([c[2] for c in cand])
                d=((C-q[t])**2).mean(1)
                k=int(d.argmin())
                f=cand[k]
                agree=float((f[5][:6]==e['ids'][t][:6]).mean())
                grip=float((f[4][6]>0)==(e['actions'][t][6]>0))
                allrows.append(dict(seed=seed,rep=e['rep'],t=int(t),d=float(np.sqrt(d[k])),agree=agree,grip=grip))
    ds=np.array([r['d'] for r in allrows if np.isfinite(r['d'])])
    print(name,'queries',len(allrows),'finite',len(ds),'dist quantiles',np.round(np.quantile(ds,[0.1,0.25,0.5,0.75,0.9]),3).tolist())
    for th in [0.1,0.2,0.3,0.5,0.8,1.0]:
        sub=[r for r in allrows if np.isfinite(r['d']) and r['d']<=th]
        if sub: print(' th',th,'frac',round(len(sub)/len(allrows),3),'agree',round(float(np.mean([r['agree'] for r in sub])),3),'grip',round(float(np.mean([r['grip'] for r in sub])),3))
