import numpy as np,json,csv,hashlib,sys,itertools
from pathlib import Path
root=Path('native');trace=root/'traces'
def write(name,rows):
    with (root/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def auc(f,s):
    d=np.subtract.outer(f,s);return float(((d>0)+.5*(d==0)).mean())
def summary(rows):
    metrics=[]
    for key in ['H','H_full','NLL','H_early','H_100','H_150','H_150_raised','H_150_down','H_motion','H_grip','Hfirst','Hsum','h01_50','h51_100','h151_200','h201_250','H_last50','H_binary','H_binary100','H_binary150','H_binary_101_150','H_binary_last50','H_pre_goal','H_post_goal','H200','H_binary200','median','p90','p95','max_H','high','switches','approach','align','close','lift','carry','lower']:
        sub=[r for r in rows if r[key] is not None];pos=[r[key] for r in sub if r['ok']];neg=[r[key] for r in sub if not r['ok']];ds=[];au=[]
        for seed in sorted(set(r['seed'] for r in sub)):
            p,n=[[r[key] for r in sub if r['seed']==seed and r['ok']==v] for v in [1,0]]
            if p and n:ds.append(float(np.mean(n)-np.mean(p)));au.append(auc(n,p))
        flip=None
        if ds:flip=np.mean(np.abs(np.array(list(itertools.product([-1,1],repeat=len(ds))))@ds)>=abs(sum(ds))-1e-10)
        metrics.append(dict(key=key,ns=len(pos),nf=len(neg),s=np.mean(pos) if pos else None,f=np.mean(neg) if neg else None,auc=auc(neg,pos) if neg and pos else None,groups=len(ds),paired=np.mean(ds) if ds else None,within_auc=np.mean(au) if au else None,exact_p=flip,diffs=json.dumps(ds)))
    return metrics
def audit(arm='base'):
    rows=[];timeline=[];starts={};cfg=json.loads((root/'model/config.json').read_text())['norm_stats']['libero_10']['action']
    for path in sorted(trace.glob(arm+'_*.npz')):
        label,seed,rep=path.stem.split('_');seed=int(seed);rep=int(rep)
        with np.load(path) as z:
            feat=z['stats'];s=z['states'];ids=z['ids'];pre=z['pre'];post=z['post'];ok=int(z['success']);r=z['reward'];n=len(r)
            assert n<=520 and (ok or n==520) and not post[:-1,-2:].all(1).any() and int(post[-1,-2:].all())==ok
            assert np.allclose(pre[1:],post[:-1]);assert np.isfinite(feat).all() and ids.min()>=31744 and ids.max()<=31999
            assert (r[-1]>0)==bool(ok);st=hashlib.sha256(s[0].tobytes()+z['rgb'][0].tobytes()).hexdigest()
            assert starts.setdefault(seed,st)==st
            logits=z['logits'].astype(np.float64);logits-=logits.max(-1,keepdims=True);lp=logits-np.log(np.exp(logits).sum(-1,keepdims=True))
            index=ids-31744;logp=np.take_along_axis(lp,index[...,None],-1)[...,0]
            H=-(np.exp(lp)*lp).sum(-1);np.testing.assert_allclose(H,feat[:,:,1],atol=1e-5);np.testing.assert_allclose(logp,feat[:,:,3],atol=1e-5)
            raw=-1+(2*np.clip(31999-ids,0,254)+1)/255;low=np.array(cfg['q01']);high=np.array(cfg['q99']);a=low+(raw+1)*.5*(high-low);a[:,6]=np.where(raw[:,6]>.5,-1,1)
            np.testing.assert_allclose(a,z['actions'],atol=1e-6)
            diff=(lp.astype('float32').__array__());cdf=np.exp(diff).astype(float).cumsum(-1)
            mismatch=int((((cdf<z['u'].astype('float32')[:,:,None]).sum(-1).clip(0,255))!=index).sum())
            height=(pre[:,[5,8]]-pre[0,[5,8]]).max(1);raised=int(height[100]>.03);m=H.mean(1)
            row=dict(arm=arm,seed=seed,rep=rep,ok=ok,n=n,initial=st,H=m.mean(),H_full=feat[:,:,0].mean(),H_motion=H[:,:6].mean(),H_grip=H[:,6].mean(),Hsum=m.mean()*7,NLL=-logp.mean(),mass=feat[:,:,2].mean(),min_mass=feat[:,:,2].min(),Hfirst=H[0,0],H_early=m[:150].mean(),H_100=m[:100].mean(),H_150=m[100:150].mean(),H_150_raised=m[100:150].mean() if raised else None,H_150_down=None if raised else m[100:150].mean(),raised=raised,goals=int(post[-1,-2:].sum()),h01_50=m[:50].mean(),h51_100=m[50:100].mean(),h151_200=m[150:200].mean(),h201_250=m[200:250].mean() if n>=250 else None,H_last50=m[-50:].mean(),p95=np.quantile(m,.95),max_H=max(m),cdf_discrepancies=mismatch,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            popen=np.exp(lp[:,6,(np.arange(255,-1,-1).clip(0,254)+.5)/255>.75]).sum(-1).clip(1e-15,1-1e-15)
            hb=-popen*np.log(popen)-(1-popen)*np.log1p(-popen)
            goal=np.where(post[:,-2:].any(1))[0];g=int(goal[0])+1 if len(goal) else None
            row.update(H_binary=hb.mean(),H_binary100=hb[:100].mean(),H_binary150=hb[:150].mean(),H_binary_101_150=hb[100:150].mean(),H_binary_last50=hb[-50:].mean(),first_goal=g,H_pre_goal=m[g-30:g].mean() if g and g>=30 else None,H_post_goal=m[g:g+30].mean() if g and g+30<=n else None,H200=m[:200].mean() if n>=200 else None,H_binary200=hb[:200].mean() if n>=200 else None,median=np.median(m),p90=np.quantile(m,.9),high=np.mean(m>.6),switches=int(np.count_nonzero(np.diff(a[:,6]))))
            obj=pre[:,3:9].reshape(n,2,3);dist=np.linalg.norm(obj-pre[:,None,:3],axis=2);idx=np.argmin(dist+.35*pre[:,-2:],axis=1);ii=np.arange(n)
            close=dist[ii,idx]<.09;up=((obj[:,:,2]-obj[0,:,2])[ii,idx]>.03)&(dist[ii,idx]<.14);dz=post[ii,5+3*idx]-pre[ii,5+3*idx]
            phase=np.select([up&(dz>.002),up&(dz<-.002),up,close&(a[:,6]>0),close],['lift','lower','carry','close','align'],default='approach')
            for name in ['approach','align','close','lift','carry','lower']:
                row[name]=m[phase==name].mean() if (phase==name).any() else None;row[name+'_n']=int(sum(phase==name))
            rows.append(row)
            for t in range(n):
                timeline.append(dict(seed=seed,rep=rep,t=t,ok=ok,H=m[t],Hfull=feat[t,:,0].mean(),NLL=-logp[t].mean(),height=height[t],progress=int(pre[t,-2:].sum()),phase=phase[t],binary=hb[t],popen=popen[t],**{f'h{i}':h for i,h in enumerate(H[t])}))
    assert len(starts)==len(set(starts.values()))
    write(arm+'_episodes.csv',rows);write(arm+'_steps.csv',timeline);write(arm+'_summary.csv',summary(rows))
    print(arm,len(rows),len(timeline),sum(r['ok'] for r in rows),sum(r['cdf_discrepancies'] for r in rows),min(r['min_mass'] for r in rows))
if __name__=='__main__':audit(*sys.argv[1:])
