"""Secondary analyses after a full panel passes. No changes to training or the decision gate."""
from collections import Counter
from pathlib import Path
import sys
import oneshot_check as c

def split(x,y):
    pairs=Counter(zip(x,y))
    return dict(kept=pairs[1,1],added=pairs[0,1],lost=pairs[1,0],missed=pairs[0,0])

def characterize(bits):
    m=sum(bits)
    # A peer candidate exists only when the rollout is a failure AND a sibling succeeded.
    return dict(success=m,zero=int(m==0),perfect=int(m==8),mixed=int(0<m<8),
                peers_for_failed=(8-m if m else 0),candidate_pairs=m*(8-m))

def self_test():
    for m in range(9):
        y=[1]*m+[0]*(8-m)
        q=characterize(y)
        assert q['candidate_pairs']==sum((1-i)*j for i in y for j in y)
        assert q['peers_for_failed']==sum(1 for v in y if v==0 and any(y))
        assert q['zero']+q['perfect']+q['mixed']==1
    assert split([1,1,0,0],[1,0,1,0])==dict(kept=1,added=1,lost=1,missed=1)
    print("verified synthetic transitions and 9 cold-start patterns")

def main(k):
    prefix='round'+str(k)+'_'
    required=['summary','pairs','groups','signals','interaction']
    if k==2:required.append('terminal')
    # Never access scores when a partial panel is on disk.
    paths=[c.d/('decision.csv' if name=='terminal' else prefix+name+'.csv') for name in required]
    if not all(p.is_file() for p in paths):raise SystemExit('Panel incomplete; no analysis performed')
    c.plan();c.init();c.panel(k)
    tags=['p1A','p1B','p1S']+(['p2'+a for a in 'CDEFG'] if k==2 else [])
    signals={r['label']:r for r in c.rows(prefix+'signals')}
    costs=[];cold=[];ep={}
    for tag in tags:
        records=c.rows(tag+'/checked')
        assert len(records)==32
        ep[tag]=records
        costs.append(cost(tag,records,8))
    for off in range(0,32,8):
        base=ep['p1A'][off:off+8]
        bits=lambda rs:[int(z['ok']) for z in rs]
        for tag,arm in [('p1A','D1'),('p1B','F1'),('p1S','G1')]:
            g=ep[tag][off:off+8]
            assert all(r[key]==q[key] for r,q in zip(g,base) for key in ('seed','rep','noise','start','image'))
            prev,cur=bits(base),bits(g)
            v=characterize(cur)
            tokens=sum(int(z['tokens']) for z in g)
            fail_tokens=sum(int(z['tokens']) for z in g if int(z['ok'])==0)
            nzt=tokens*v['mixed'];sd=fail_tokens*v['mixed']
            cold.append(dict(pool=tag,arm=arm,seed=g[0]['seed'],**v,**split(prev,cur),
                 broke_zero=int(not any(prev) and any(cur)),introduced_zero=int(any(prev) and not any(cur)),
                 tokens=tokens,eligible=nzt,sdpo_tokens=sd,reward_tokens=nzt-sd,
                 inactive=tokens-nzt))
    for arm in ('D1','F1','G1'):
        sub=[z for z in cold if z['arm']==arm];obs=signals[arm]
        for a,b in [('tokens','tokens'),('eligible','active'),('sdpo_tokens','sdpo'),('success','wins'),
                    ('peers_for_failed','with_peer'),('zero','all_fail'),('perfect','all_win')]:
            assert sum(z[a] for z in sub)==int(obs[b])
    ys={};retention=[];layouts=[]
    for arm in c.rows(prefix+'summary'):
        a=arm['label'];g=c.rows('eval_'+a+'/checked')
        assert len(g)==24 and [int(x['seed']) for x in g]==list(range(192100,192124))
        ys[a]=[int(x['ok']) for x in g]
        costs.append(cost('eval_'+a,g,12))
    for j in range(1,k+1):
        for a in 'CDEFG':
            label=a+str(j)
            prev=c.base[a] if j==1 else a+'1'
            for ref in sorted({'A',c.base[a],prev}):
                retention.append(dict(label=label,reference=ref,**split(ys[ref],ys[label])))
        interaction=[]
        for i,s in enumerate(range(192100,192124)):
            y={a:ys[a+str(j)][i] for a in 'CDEFG'}
            interaction.append(y['F']-y['E']-y['D']+y['C'])
            layouts.append(dict(round=j,seed=s,A=ys['A'][i],B=ys['B'][i],S=ys['S'][i],
                **y,interaction=interaction[-1]))
        assert sum(interaction)==int(c.rows(prefix+'interaction')[j-1]['interaction_net'])
    assert sum(x['n'] for x in costs if x['tag'].startswith('p'))==(96 if k==1 else 256)
    assert sum(x['n'] for x in costs if x['tag'].startswith('eval'))==72+120*k
    c.fixed(prefix+'cold',cold);c.fixed(prefix+'retention',retention)
    c.fixed(prefix+'layouts',layouts);c.fixed(prefix+'costs',costs)
    print('verified cold-start coverage, retention and unique costs',k)

def cost(tag,g,b):
    times=[c.one(tag+'/block%02d/timing'%off) for off in range(0,len(g),b)]
    assert all(t['policy']==g[0]['policy'] and t['tag']==tag and int(t['off'])==i*b for i,t in enumerate(times))
    return dict(tag=tag,n=len(g),steps=sum(int(r['n']) for r in g),reset_steps=10*len(g),
                tokens=sum(int(r['tokens']) for r in g),block_seconds=round(sum(float(t['seconds']) for t in times),5))

if __name__=='__main__':
    if sys.argv[1:]==['--test']:self_test()
    else:
        assert sys.argv[1:] in (['1'],['2'])
        main(int(sys.argv[1]))
