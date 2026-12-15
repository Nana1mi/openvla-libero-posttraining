"""Old-policy stopped paths. No new trajectory outcomes are used in this analysis."""
from pathlib import Path
import itertools
import numpy as np
import torch
from verify import read,save,sha

root=Path('horizon/path_support')
stamps={'rep':'a29e438903592367c79f3a70a5b0a05a3566ba192881f5d916c14879721aebc4',
        'curve':'26757c7c61ab2b4ff79add9995754bc9387d4be3c205503fd4ab5f22cefc45c0'}

def checkpoints():
    for panel,stamp in stamps.items():
        path=Path('horizon')/panel/'weights.csv';assert sha(path)==stamp
        for r in read(path):
            f=Path(r['path']);assert sha(f)==r['sha256']
            yield panel,r['arm'],torch.load(f,map_location='cpu',weights_only=True).float()

def histories():
    index=Path('native/base_episodes.csv');assert sha(index)=='adc5b4a94ce8e26d1386aceb5eb27b715310d7966fcc9b00ff4846349d0fec06'
    rows=read(index);assert sorted((int(r['seed']),int(r['rep'])) for r in rows)==list(itertools.product(range(83200,83204),range(8)))
    for r in rows:
        s=int(r['seed']);i=int(r['rep']);path=Path('native/traces')/f'base_{s}_{i}.npz'
        assert sha(path)==r['sha256'] and r['arm']=='base'
        with np.load(path) as x:
            n=len(x['ids']);ids=torch.from_numpy(x['ids']).long()-31744;post=x['post'][:,-2:]
            assert ids.shape==(n,7) and ids.min()>=0 and ids.max()<256 and int(r['n'])==n
            hit=np.flatnonzero(post.sum(1)>=1);stop=int(hit[0]+1) if len(hit) else n
            y=int(post[-1].sum()==2);assert int(x['success'])==y==int(r['ok']) and (y or n==520)
            assert not (post[:-1].sum(1)==2).any() and int(r['first_goal'])==(stop if len(hit) else -1)
            u=x['u'];np.testing.assert_array_equal(u,np.random.default_rng(100*s+i).random((n,7)))
            z=torch.from_numpy(x['logits']).double();h=torch.from_numpy(x['hidden']).float()
            p=z.log_softmax(-1);cdf=p.exp().cumsum(-1)
            idx=ids[...,None];right=cdf.gather(-1,idx).squeeze(-1)
            left=cdf.gather(-1,(idx-1).clamp_min(0)).squeeze(-1)*(ids>0)
            noise=torch.from_numpy(u).float();assert ((noise>=left-2e-6)&(noise<=right+2e-6)).all()
            yield s,i,h,p,ids,stop,int(bool(len(hit))),y

def per_step(p,q,ids):
    logratio=(q-p).gather(-1,ids[...,None]).squeeze(-1)
    k=(p.exp()*(p-q)).sum(-1)
    def interval(lp):
        probs=lp.exp();end=probs.cumsum(-1).gather(-1,ids[...,None]).squeeze(-1)
        mass=probs.gather(-1,ids[...,None]).squeeze(-1)
        return end-mass,end,mass
    a,b,mass=interval(p);c,d,_=interval(q)
    assert mass.min()>1e-12
    # Conditional on a logged token, the common random number is uniform in its P interval.
    match=((torch.minimum(b,d)-torch.maximum(a,c))/mass).clamp(0,1)
    return logratio,k,match

def checks():
    # Stop at the second bit if its value is one. Enumerate disjoint variable-length paths.
    p_mass=q_mass=chain=direct=common=overlap=lost=gained=yp=yq=0.
    for bits in itertools.product((0,1),repeat=3):
        if bits[1] and bits[2]:continue
        n=2 if bits[1] else 3;ids=torch.tensor(bits[:n]);a=b=joint=1.;pp=[];qq=[]
        for j,x in enumerate(bits[:n]):
            prev=bits[j-1] if j else 0
            u=.2+.1*j+.15*prev;v=.55-.05*j-.15*prev
            pp.append([u,1-u]);qq.append([v,1-v]);a*=pp[-1][x];b*=qq[-1][x];joint*=min(pp[-1][x],qq[-1][x])
        p=torch.tensor(pp,dtype=torch.float64).log();q=torch.tensor(qq,dtype=torch.float64).log()
        lr,k,match=per_step(p,q,ids);assert abs(a*float(lr.sum().exp())-b)<1e-12
        assert abs(a*float(match.prod())-joint)<1e-12
        p_mass+=a;q_mass+=b;chain+=a*float(k.sum());direct+=a*np.log(a/b)
        common+=joint;overlap+=min(a,b);y=int(bits[n-1]==1);yp+=a*y;yq+=b*y
        lost+=max(a-b,0)*y;gained+=max(a-b,0)*(1-y)
        r0,k0,m0=per_step(p,p,ids);assert not r0.any() and not k0.any() and abs(float(m0.prod())-1)<1e-12
    assert max(abs(p_mass-1),abs(q_mass-1),abs(chain-direct),abs(lost+gained+overlap-1))<1e-12
    assert -lost-1e-12<=yq-yp<=gained+1e-12 and common<overlap
    print('exact variable-length enumeration, chain KL, overlap, outcome bound, CDF coupling and identity passed')

@torch.no_grad()
def run():
    checks();root.mkdir(exist_ok=True);heads=list(checkpoints());rows=[];summary=[]
    for s,i,h,p,ids,stop,hit,y in histories():
        for panel,arm,w in heads:
            q=(p+(h@w.T).double()).log_softmax(-1);lr,k,match=per_step(p,q,ids)
            for phase,sl,outcome in [('reach',slice(0,stop),hit),('full',slice(None),y),('late',slice(stop,None),y),('early',slice(0,stop),y)]:
                if phase in ('late','early') and not (panel=='rep' and arm in ('opsd','sft')):continue
                # Late-only and early-only change only the indicated factors; the outcome is terminal.
                r=float(lr[sl].sum());kept=float(np.exp(min(0.,r)));n=len(lr[sl])
                rows.append(dict(panel=panel,arm=arm,phase=phase,seed=s,rep=i,steps=n,outcome=outcome,
                                 kl=float(k[sl].sum()),logratio=r,overlap=kept,shared=float(match[sl].prod()),
                                 loss_mass=outcome*(1-kept),gain_mass=(1-outcome)*(1-kept)))
    assert len(rows)==32*(16*2+4)
    for panel,arm,phase in sorted({(r['panel'],r['arm'],r['phase']) for r in rows}):
        part=[r for r in rows if (r['panel'],r['arm'],r['phase'])==(panel,arm,phase)]
        assert len(part)==32
        mean=lambda key:float(np.mean([r[key] for r in part]))
        ratio=np.exp([r['logratio'] for r in part]);assert np.isfinite(ratio).all()
        ess=ratio.sum()**2/(ratio@ratio);a=np.array([r['overlap'] for r in part]);seed=np.array([r['seed'] for r in part])
        leave=[a[seed!=s].mean() for s in np.unique(seed)]
        row=dict(panel=panel,arm=arm,phase=phase,layouts=4,episodes=32,
                 **{key:mean(key) for key in ('steps','outcome','kl','overlap','shared','loss_mass','gain_mass')},
                 ratio_mean=ratio.mean(),ess=ess,largest_share=ratio.max()/ratio.sum(),loo_min=min(leave),loo_max=max(leave))
        assert abs(row['overlap']+row['loss_mass']+row['gain_mass']-1)<1e-10
        summary.append(row)
        if arm in ('opsd','sft','rev8','sft8','fwd8'):print(arm,phase,*(round(float(row[key]),5) for key in ('kl','overlap','shared','ratio_mean','ess')))
    save(root/'summary.csv',summary);save(root/'traces.csv',rows)

if __name__=='__main__':run()
