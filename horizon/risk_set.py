"""Peer baselines at pre-action states. No self return, length or future event in baseline."""
import itertools
import numpy as np

methods=('loo','stage','clock','age','deadline','clock_back','age_back','deadline_back')

def profile(pre,y,cap=520):
    pre=np.asarray(pre)
    assert 0<len(pre)<=cap and y in (0,1) and (y or len(pre)==cap)
    assert pre.shape==(len(pre),2) and np.isin(pre,[0,1]).all() and not pre.all(1).any()
    phase=(pre[:,0]+2*pre[:,1]).astype(int)
    step=np.arange(len(pre));start=np.maximum.accumulate(np.where(np.r_[True,phase[1:]!=phase[:-1]],step,0))
    return dict(phase=phase,age=step-start,y=int(y),cap=cap)

def peers(target,others):
    assert len(others)>0 and all(x is not target and x['cap']==target['cap'] for x in others)
    s=target['phase'];age=target['age'];t=np.arange(len(s));remaining=target['cap']-t
    # Align with the first contiguous visit to each predicate pattern on every other rollout.
    first=np.full((len(others),3),-1,dtype=int);last=first.copy()
    for i,x in enumerate(others):
        for stage in range(3):
            found=np.flatnonzero(x['phase']==stage)
            if not len(found):continue
            first[i,stage]=found[0]
            end=np.flatnonzero(x['phase'][found[0]:]!=stage)
            last[i,stage]=int(end[0]) if len(end) else len(x['phase'])-found[0]
    n=np.array([len(x['phase']) for x in others])[:,None];y=np.array([x['y'] for x in others])[:,None]
    clock=t<n;stage=first[:,s]>=0;aligned=stage&(age<last[:,s])
    duration=n-(first[:,s]+age)
    within=aligned&(duration<=remaining)
    # Eligible peers that did not finish in the remaining budget contribute zero in deadline.
    masks=dict(loo=np.ones_like(stage),stage=stage,clock=clock,age=aligned,deadline=aligned)
    out={};support={}
    for name,mask in masks.items():
        hits=(y*(within if name=='deadline' else mask)).sum(0);count=mask.sum(0)
        out[name]=hits/np.maximum(1,count);support[name]=count
        assert ((out[name]>=0)&(out[name]<=1)).all()
    for key in ('clock','age','deadline'):
        out[key+'_back']=np.where(support[key]>0,out[key],out['loo'])
        support[key+'_back']=support[key]
    return out,support

def group(records,indices):
    assert len(indices)==len(set(indices))>=2
    return {i:peers(records[i],[records[j] for j in indices if i!=j]) for i in indices}

def tests():
    def p(states,y=1):return profile([[s%2,s//2] for s in states],y,6)
    i=p([0,0,0,1,1,1],0);a=p([0,1,1,1,1]);b=p([0,2,2]);c=p([0,1,0,1,1,1],0)
    v,z=peers(i,[a,b,c]);assert z['age'][3]==2 and z['age'][4]==1
    assert v['age'][3]==.5 and v['deadline'][3]==0 and v['clock'][5]==0
    assert v['loo'][5]==2/3 and v['stage'][5]==.5
    assert z['clock'][5]==1 and v['clock_back'][5]==0 and v['age_back'][3]==.5
    win=p([0,1,1,1,1,1],1);same=peers(win,[a,b])[0]
    for m in ('clock','age'):
        assert same[m][-1]==0 and np.all(same[m+'_back']==1)
    for cut in range(1,7):
        changed=p([0,0,0,1,1,1][:cut]);w,_=peers(changed,[c,b,a])
        for name in methods:np.testing.assert_array_equal(w[name],v[name][:cut])
    # Exact binary policy: accept now or make a final attempt. Variable stopping time.
    # A common logit determines both attempts; the scores add. Verify the baseline cancels.
    prob=.3;paths=[(prob,1-prob,0,p([0])),((1-prob)*prob,-prob,1-prob,p([0,1])),
                    ((1-prob)**2,-prob,-prob,p([0,1,1,1,1,1],0))]
    totals={m:0. for m in methods};normalized=0.
    for left,right in itertools.product(paths,repeat=2):
        mass=left[0]*right[0];own=left[3];other=right[3].copy();bases,_=peers(own,[other])
        for m in methods:
            adj=own['y']-bases[m];g=left[1]*adj[0]+(left[2]*adj[1] if left[2] else 0.)
            totals[m]+=mass*g
            if m=='loo':normalized+=mass*g/len(adj)
    truth=2*prob*(1-prob)**2
    assert max(abs(v-truth) for v in totals.values())<1e-12 and abs(normalized-truth)>.01
    print('passed reversals, future replacement, zero support, unequal deadlines, exact gradient',totals,'length normalized',normalized)

if __name__=='__main__':tests()
