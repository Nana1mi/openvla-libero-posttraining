"""Within-packet intervention, measured on exactly the frames where the loss moves mass."""
from pathlib import Path
import json,sys,time
import numpy as np
from mass_suffix import root,prepare,selected,probabilities,tasks,decode
from verify import read,save,sha


def check_pair(z,rows):
    assert z.shape==(len(rows),2,7,256) and np.isfinite(z).all()
    for pair,r in zip(z,rows):
        d=r['d']
        np.testing.assert_array_equal(pair[0,:d+1],pair[1,:d+1])


def metrics(z,ref,rows,grid):
    check_pair(z,rows)
    p,q=probabilities(z[:,0]),probabilities(z[:,1]);old=probabilities(ref)
    tv=.5*abs(p-q).sum(-1);replay=.5*abs(p-old).sum(-1)
    values=[]
    for i,r in enumerate(rows):
        d=r['d'];k=d+1;pos=grid[:,k];diff=p[i,k]-q[i,k]
        w1=float(abs(np.cumsum(diff)[:-1])@abs(np.diff(pos)))
        assert abs(diff@pos)<=w1+1e-12 and w1<=tv[i,k]*np.ptp(pos)+1e-12
        values.append(dict(**r,next_tv=tv[i,k],w1=w1,range_fraction=w1/np.ptp(pos),
                           replay_tv=replay[i,k],mode_shift=abs(pos[p[i,k].argmax()]-pos[q[i,k].argmax()]),
                           intervention=abs(grid[r['base'],d]-grid[r['alt'],d]),
                           fixed_tail_grip=abs(p[i,6,:65].sum()-q[i,6,:65].sum()),
                           next_above_half=int(tv[i,k]>.5)))
    return values


def test(grid):
    rows=[dict(d=d,base=130,alt=131) for d in range(6)]
    z=np.zeros((6,2,7,256));ref=z[:,0].copy()
    assert all(v['next_tv']==0 for v in metrics(z,ref,rows,grid))
    for i in range(6):
        z[i,0,i+1,0]=100.;z[i,1,i+1,-1]=100.
    assert all(abs(v['range_fraction']-1)<1e-10 for v in metrics(z,ref,rows,grid))
    z[3,1,3,3]+=1
    try:check_pair(z,rows)
    except AssertionError:pass
    else:raise AssertionError('future leakage not detected')
    print('passed identical prefixes, endpoint controls, and deliberate leakage')


def infer(pi,sub,rgb,logged,alt):
    from fit import predict,prompts
    prompts.append(tasks[sub[0]['task']][1])
    try:
        inp=np.repeat(rgb,2,axis=0);ids=np.stack([logged,alt],axis=1).reshape(-1,7)
        z=predict(pi,inp,ids,-1).reshape(len(sub),2,7,256)
    finally:prompts.pop()
    check_pair(z,sub)
    return z


def run(mode):
    rows=prepare();sample=sha(root/'sample.csv');assert sample=='a708e654de7797160d12e48f12d6a258dca80d16f217ad81a1cf38be73473546'
    cfg=json.loads(Path('native/model/config.json').read_text())['norm_stats']['libero_10']['action']
    grid=decode(np.tile(np.arange(31744,32000)[:,None],(1,7)),cfg)
    np.testing.assert_array_equal(np.where(grid[:,6]<0)[0],np.arange(65));test(grid)
    path=root/'index.csv';saved=read(path) if path.exists() else []
    meta=dict(sample=sample,design=sha(Path('horizon/mass_suffix.py')),script=sha(Path(__file__)),
              fit=sha(Path('native/fit.py')),policy=sha(Path('native/policy.py')),config=sha(Path('native/model/config.json')))
    assert len(saved)<=28
    if mode=='--audit':assert len(saved)==28
    seen=[];details=[];pi=None
    for i,(sub,rgb,logged,alt,ref) in enumerate(selected(rows)):
        seen.extend(sub);s,j=sub[0]['seed'],sub[0]['rep'];p=root/f'{s}_{j}.npz'
        stamp=dict(**meta,seed=s,rep=j,rows=len(sub),file=str(p))
        if i<len(saved):
            v=saved[i];assert all(str(value)==v[key] for key,value in stamp.items()) and sha(p)==v['sha256']
            with np.load(p,allow_pickle=False) as x:
                np.testing.assert_array_equal(x['logged'],logged);np.testing.assert_array_equal(x['alt'],alt);z=x['z']
        elif mode=='--check':
            assert not p.exists();continue
        else:
            assert mode=='--run' and not p.exists()
            if pi is None:
                from policy import Native
                pi=Native()
            start=time.monotonic();z=infer(pi,sub,rgb,logged,alt)
            tmp=p.with_suffix('.part.npz');np.savez(tmp,z=z,logged=logged,alt=alt);tmp.replace(p)
            saved.append(dict(**stamp,sha256=sha(p),seconds=time.monotonic()-start));save(path,saved)
            print('saved',s,j,len(saved),flush=True)
        check_pair(z,sub)
        if mode=='--audit':details.extend(metrics(z,ref,sub,grid))
    assert seen==rows
    if mode!='--audit':return
    assert len(details)==672
    stats=[]
    for label,ks in [('all',[0,1]),('drawer',[0]),('microwave',[1])]:
        for m in ('adjacent','rank'):
            part=[v for v in details if v['method']==m and v['task'] in ks]
            w=np.array([r['weight'] for r in part]);w/=w.sum()
            values={key:w@np.array([r[key] for r in part]) for key in ('next_tv','replay_tv','w1','range_fraction','fixed_tail_grip','next_above_half')}
            stats.append(dict(group=label,method=m,draws=len(part),layouts=len({r['seed'] for r in part}),**values));print(stats[-1])
    save(root/'detail.csv',details);save(root/'summary.csv',stats)
    print('verified suffix',len(details))


if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1] in ('--check','--run','--audit')
    run(sys.argv[1])
