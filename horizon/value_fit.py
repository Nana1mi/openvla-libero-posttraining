"""Fit two fixed CPU ridge models and score within-layout choice. No online action access assumed."""
import os,itertools
import numpy as np
from verify import save,read,sha
from value_replay import root,plan,verify
def emit(name,rows):
    f=root/name
    if f.exists():assert read(f)==[{k:str(v) for k,v in r.items()} for r in rows]
    else:save(f,rows)
    print(name,len(rows),sha(f),flush=True)
def check():
    rows=read(root/'manifest.csv');assert len(rows)==160
    feats=[];events=[];coords=[];groups={}
    for i,(r,q) in enumerate(zip(rows,plan(),strict=True)):
        f=root/(r['seed']+'_'+r['rep']+'.npz')
        assert verify(f,q)==r
        groups.setdefault(r['seed'],[]).append(i)
        with np.load(f,allow_pickle=False) as a:
            z=a['xyz'];u=a['ctrl'];p=a['placed'].astype(bool);c=a['hits'].astype(bool)
            feat=np.r_[float(r['task']=='3'),z[0].ravel(),u.reshape(12,16,7).mean(1).ravel()]
            rel=z[1:]-z[0]
            strict=(p & (c[:,::-1].cumsum(0)==0)).any(0)
            feats.append(feat);coords.append(rel[15::16])
            events.append(np.stack([c.any(0), (np.linalg.norm(rel,axis=2)>=.05).any(0), p.any(0),strict]))
    assert len(groups)==len({r['state'] for r in rows})==40
    for ix in groups.values():assert len(ix)==4 and len({rows[i]['state'] for i in ix})==1
    train=np.array([r['pool']!='retest_pool' for r in rows]);assert train.sum()==96
    x=np.array(feats,dtype=float);y=np.array(events,dtype=int);z=np.array(coords)
    sd=x[train].std(0);x=(x-x[train].mean(0))/np.where(sd<1e-10,1.,sd)
    def ridge(a):
        t=a.reshape(160,-1);mean=t[train].mean(0)
        w=np.linalg.solve(x[train].T@x[train]+10*np.eye(x.shape[1]),x[train].T@(t[train]-mean))
        assert np.isfinite(w).all()
        return (x@w+mean).reshape(a.shape)
    m=ridge(z);scores=ridge(y);disp=np.linalg.norm(m,axis=-1).max(axis=1)
    assert z.shape==(160,12,2,3) and y.shape==(160,4,2)
    labels=['touch','move','place','strict'];names='AB'
    detail=[];results=[];diag=[]
    for s,ix in groups.items():
        i=ix[0];src=rows[i]
        r=dict(split='fit' if train[i] else 'hold',task=src['task'],seed=s)
        ab=drop=add=reverse=0
        for a,b in itertools.combinations(ix,2):
            delta=y[a]-y[b]
            ab+=int(delta[2,0]*delta[2,1]<0)
            drop+=int(((delta[2]!=0)&(delta[3]==0)).sum())
            add+=int(((delta[2]==0)&(delta[3]!=0)).sum())
            reverse+=int((delta[2]*delta[3]<0).sum())
        assert reverse==0
        diag.append(dict(**r,ab=ab,decisive_to_tie=drop,tie_to_decisive=add,reversed=reverse,
            static_mse=float(np.mean(z[ix]**2)),ridge_mse=float(np.mean((z[ix]-m[ix])**2))))
        for k,name in enumerate(labels):
            for j,g in enumerate(names):
                obs=y[ix,k,j];methods={'random':np.zeros(4),'event':scores[ix,k,j],'oracle':obs}
                if k==1:methods.update(motion=disp[ix,j])
                for arm,values in methods.items():
                    valid=[(a,b) for a,b in itertools.permutations(range(4),2) if obs[a]>obs[b]]
                    w=sum(int(values[a]>values[b]) for a,b in valid)
                    t=sum(int(values[a]==values[b]) for a,b in valid)
                    gap=float(obs.max()-obs[values==values.max()].mean())
                    assert arm!='oracle' or (gap==0 and w==len(valid))
                    results.append(dict(**r,event=name,goal=g,arm=arm,n=len(valid),wins=w,ties=t,regret=gap))
                for h,a in enumerate(ix):
                    detail.append(dict(**r,rep=rows[a]['rep'],event=name,goal=g,y=int(obs[h]),score=scores[a,k,j],motion=disp[a,j]))
    emit('candidate.csv',detail);emit('layout.csv',diag);emit('ranking.csv',results)
    gate=True
    for split in ['fit','hold']:
        items=[r for r in diag if r['split']==split]
        flipped=[sum(r['ab']>0 for r in items if r['task']==k) for k in ('2','3')]
        gate &= sum(flipped)>=4 and (split=='fit' or min(flipped)>0)
        print(split,'layout reversals',flipped,'changed ties',sum(a['decisive_to_tie'] for a in items),sum(a['tie_to_decisive'] for a in items),
            'rmse mm',*[round(1000*np.sqrt(np.mean([a[key] for a in items])),4) for key in ['static_mse','ridge_mse']])
    print('gate',gate)
    for k in labels:
        for j in names:
            for method in ['event','motion','random']:
                if method=='motion' and k!='move':continue
                a=[r for r in results if r['event']==k and r['goal']==j and r['arm']==method and r['split']=='hold']
                ok=[(r['wins']+.5*r['ties'])/r['n'] for r in a if r['n']]
                assert len(a)==16
                print(k,j,method,len(ok),round(float(np.mean(ok)),4) if ok else '-',round(float(np.mean([r['regret'] for r in a])),4))
    print('verified value_fit')
if __name__=='__main__':check()
