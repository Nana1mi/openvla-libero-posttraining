"""Disjoint-quartet disagreement at the frozen action head. Shared data, not 70 samples."""
from pathlib import Path
import itertools
import numpy as np
from verify import read,save,sha
from risk_set import methods,profile,group,tests

root=Path('horizon/risk_back')
combos=list(itertools.combinations(range(8),4))
opposite=[combos.index(tuple(i for i in range(8) if i not in a)) for a in combos]

def gram(h,score):
    n=len(h);d=h.shape[1];u=h.reshape(n*d,-1);v=score.reshape(n*d,-1)
    return ((u@u.T)*(v@v.T)).reshape(n,d,n,d).sum((1,3))

def cached(rows):
    profiles=[];features=[];scores=[];counts=[]
    for i,r in enumerate(rows):
        assert int(r['rep'])==i and r['arm']=='base'
        f=Path('native/traces')/f"base_{r['seed']}_{i}.npz";assert sha(f)==r['sha256']
        with np.load(f) as x:
            y=int(x['success']);assert y==int(r['ok']) and len(x['ids'])==int(r['n'])
            pre=x['pre'][:,-2:];post=x['post'][:,-2:];np.testing.assert_array_equal(pre[1:],post[:-1])
            assert int(post[-1].all())==y
            profiles.append(profile(pre,y));features.append(x['hidden'][::8].astype(np.float64))
            z=x['logits'][::8].astype(np.float64);z-=z.max(-1,keepdims=True);p=np.exp(z);p/=p.sum(-1,keepdims=True)
            ids=x['ids'][::8].astype(int)-31744;assert ids.min()>=0 and ids.max()<256
            score=-p;score[np.arange(len(ids))[:,None],np.arange(7),ids]+=1
            scores.append(score);counts.append(len(ids))
    return profiles,np.concatenate(features),np.concatenate(scores),np.cumsum([0]+counts)

def investigate(seed,rows):
    profiles,h,score,offset=cached(rows);K=gram(h,score)
    assert np.isfinite(K).all();np.testing.assert_allclose(K,K.T,atol=1e-7)
    # Check the Gram contraction against an explicit 256 x 4096 parameter gradient.
    w=np.random.default_rng(seed).normal(size=len(h));direct=(score*w[:,None,None]).reshape(-1,256).T@h.reshape(-1,4096)
    np.testing.assert_allclose(w@K@w,(direct**2).sum(),rtol=1e-10)
    names=(*methods,'loo_length','zero');A={m:np.zeros((70,len(h))) for m in names}
    empty={m:0 for m in methods};frames=0;diff=0
    for j,ids in enumerate(combos):
        for i,(baseline,available) in group(profiles,ids).items():
            sl=slice(offset[i],offset[i+1]);y=profiles[i]['y'];frames+=sl.stop-sl.start
            for m in methods:
                A[m][j,sl]=y-baseline[m][::8];empty[m]+=int((available[m][::8]==0).sum())
            diff+=int((baseline['age'][::8]!=baseline['deadline'][::8]).sum())
            A['loo_length'][j,sl]=A['loo'][j,sl]*65/(sl.stop-sl.start);A['zero'][j,sl]=y
    details=[];summary=[];index=np.arange(35);other=np.asarray(opposite)[:35]
    assert set(other)==set(range(35,70))
    for m in names:
        a=A[m]/(4*65*7);B=a@K@a.T;norm=np.diag(B).clip(0)
        delta=(norm[index]+norm[other]-2*B[index,other])/2
        assert np.min(delta)>-1e-9
        for j,k,u in zip(index,other,delta):
            details.append(dict(seed=seed,method=m,one=j,two=k,half_square=u,cross=B[j,k],one_norm_sq=norm[j],two_norm_sq=norm[k]))
        summary.append(dict(seed=seed,method=m,successes=sum(p['y'] for p in profiles),frames=len(h),
                            mean_square=norm.mean(),cross=B[index,other].mean(),disagreement=delta.mean(),
                            norm_of_mean_sq=B.mean(),empty=empty[m]/frames if m in methods else '',
                            deadline_changed=diff/frames,zero_groups=int((norm<1e-20).sum())))
    ref=summary[0]['disagreement']
    for r in summary:r['relative']=r['disagreement']/ref if ref>1e-12 else ''
    print(seed,summary[0]['successes'],'successes',len(h),'frames, deadline changes',diff/frames,
          [(r['method'],round(r['disagreement'],5),r['zero_groups']) for r in summary],flush=True)
    return summary,details

def main():
    tests();root.mkdir(exist_ok=True);table=Path('native/base_episodes.csv')
    assert sha(table)=='adc5b4a94ce8e26d1386aceb5eb27b715310d7966fcc9b00ff4846349d0fec06'
    summary=[];details=[]
    for seed in range(83200,83204):
        rows=[r for r in read(table) if int(r['seed'])==seed];assert len(rows)==8
        s,d=investigate(seed,rows);summary+=s;details+=d
    assert len(summary)==40 and len(details)==1400
    prior=Path('horizon/risk_audit/layouts.csv');old=read(prior) if prior.exists() else []
    if prior.exists():assert len(old)==28 and sha(prior)=='ef1db4885196f9fb07edd55d780fbddb8952203a902f019e58e91c2309ce1ee6'
    for row in old:
        same,=[r for r in summary if r['method']==row['method'] and r['seed']==int(row['seed'])]
        for key in ('disagreement','mean_square','cross','zero_groups'):
            np.testing.assert_allclose(float(row[key]),same[key],rtol=1e-10,atol=1e-12)
    save(root/'layouts.csv',summary);save(root/'splits.csv',details)

if __name__=='__main__':main()
