"""Unique natural prefix contrasts: command-unit W1, sampling and training support."""
import hashlib,json
from pathlib import Path
import numpy as np
from paired_prefix import load,soft,root,pool,history
from verify import read,save,sha
from decode_audit import decode


def effect(x,y,t,d,grid):
    a,b=sorted([x,y],key=lambda e:e['ids'][t,d])
    np.testing.assert_array_equal(a['pics'][t],b['pics'][t])
    np.testing.assert_array_equal(a['states'][t],b['states'][t])
    np.testing.assert_array_equal(a['ids'][t,:d],b['ids'][t,:d])
    np.testing.assert_array_equal(a['logits'][t,:d+1],b['logits'][t,:d+1])
    i,j=[int(e['ids'][t,d])-31744 for e in (a,b)]
    assert 0<=i<j<256
    z=soft(a['logits'][t,d]);p,q=[soft(e['logits'][t,d+1]) for e in (a,b)]
    pos=grid[:,d+1];change=abs(grid[i,d]-grid[j,d])
    tv=.5*abs(p-q).sum()
    w1=(abs(np.cumsum(p-q)[:-1])*abs(np.diff(pos))).sum()
    assert abs((p-q)@pos)<=w1+1e-12 and w1<=tv*np.ptp(pos)+1e-12
    key=hashlib.sha256(b''.join([a['pics'][t].tobytes(),a['states'][t].tobytes(),a['ids'][t,:d].tobytes()])).hexdigest()
    return dict(key=key,lo=i,hi=j,delta=change,tv=tv,w1=w1,mean_delta=abs((p-q)@pos),
                mode_delta=abs(pos[p.argmax()]-pos[q.argmax()]),p_lo=z[i],p_hi=z[j],
                move_if_lo=.5*z[j]/(z[i]+z[j]),move_if_hi=.5*z[i]/(z[i]+z[j]))


def main():
    assert sha(root/'pairs.csv')=='7c5a065cc00b0da95aa1487687682cc2701132ffb084531cfe475a4969cf07ca'
    cfg=json.loads(Path('native/model/config.json').read_text())['norm_stats']['libero_10']['action']
    grid=decode(np.tile(np.arange(31744,32000)[:,None],(1,7)),cfg)
    np.testing.assert_array_equal(np.where(grid[:,6]<0)[0],np.arange(65))
    table=read(root/'pairs.csv');data={};summary=[]
    for tag,src in [('expand',pool),('history',history)]:
        rows=[r for r in table if r['pool']==tag and int(r['dist'])==1]
        for seed in sorted({r['seed'] for r in rows}):
            records=[r for r in read(src) if r['seed']==seed]
            ys=[int(r['ok']) for r in records];mixed=int(min(ys)<max(ys))
            batch=[load(r,tag=='history') for r in records]
            for r in rows:
                if r['seed']!=seed:continue
                t,d=int(r['t']),int(r['d'])
                v=effect(batch[int(r['first'])],batch[int(r['second'])],t,d,grid)
                assert abs(float(r['tv'])-v['tv'])<1e-12 and abs(float(r['command_delta'])-v['delta'])<1e-10
                key=(tag,seed,t,d,v['lo'],v['hi'],v['key'])
                if key in data:
                    assert all(data[key][k]==val for k,val in v.items());data[key]['multiplicity']+=1
                else:
                    data[key]=dict(pool=tag,seed=seed,t=t,d=d,mixed=mixed,stride8=int(t%8==0),
                                   used_pair_mass=int(tag=='expand' and int(seed)<97300 and mixed and t%8==0),multiplicity=1,**v)
            del batch
        sub=[r for r in data.values() if r['pool']==tag]
        stats=dict(pool=tag,pairs=len(rows),unique=len(sub),layouts=len({r['seed'] for r in sub}),
                   high_tv=sum(r['tv']>.5 for r in sub),actually_used=sum(r['used_pair_mass'] for r in sub),
                   mean_tv=np.mean([r['tv'] for r in sub]),median_tv=np.median([r['tv'] for r in sub]))
        assert sum(r['multiplicity'] for r in sub)==len(rows)
        summary.append(stats);print(stats)
        for r in sub:print(tag,r['seed'],r['t'],r['d'],r['multiplicity'],r['tv'],r['w1'],r['mode_delta'])
    for name,items in [('unique',list(data.values())),('support',summary)]:
        p=root/(name+'.csv')
        if p.exists():assert read(p)==[{k:str(v) for k,v in r.items()} for r in items]
        else:save(p,items)


if __name__=='__main__':main()
