"""Independent checks for the logged inverse CDF draws and OpenVLA commands."""
import json, os, sys
from pathlib import Path
import numpy as np
from decode_audit import decode
from verify import read, save, sha

root = Path('horizon')
out = root/'draw_check'
cfg = json.loads(Path('native/model/config.json').read_text())['norm_stats']['libero_10']['action']


def commands(ids, actions):
    assert ids.shape == actions.shape and np.issubdtype(ids.dtype, np.integer)
    error = abs(decode(ids,cfg)-actions).max()
    assert error < 1e-8
    np.testing.assert_array_equal(actions[:,6], np.where(ids[:,6]<31809,-1,1))
    return error


def draws(raw, ids, u, stats, frozen):
    assert raw.dtype == np.float16 and raw.shape == (*ids.shape,256)
    assert stats.shape == (*ids.shape,5) and u.shape == ids.shape
    assert np.isfinite(raw).all() and np.isfinite(stats).all() and ((u>=0)&(u<1)).all()
    assert ids.min()>=31744 and ids.max()<32000
    idx = (ids-31744)[...,None]
    pick = lambda p: np.take_along_axis(p,idx,axis=-1)[...,0]
    z = raw.astype(float); z -= z.max(-1,keepdims=True)
    weights = np.exp(z); p = weights/weights.sum(-1,keepdims=True)
    upper = pick(p.cumsum(-1)); lower = upper-pick(p)
    uniform = u.astype(np.float32).astype(float)
    naive = (lower>=uniform)|(upper<uniform)
    # Frozen BF16 values are exact except at the bottom of the FP16 range.
    if frozen:
        # FP16 has 10 explicit mantissa bits, BF16 has 7.
        bits = raw.view(np.uint16)
        tiny = (bits & 0x7c00)==0
        assert not np.any((bits[~tiny]&7)!=0)
        # For small exponents, test BF16 representability in float32 instead.
        sub = raw[tiny].astype(np.float32)
        assert not np.any(sub.view(np.uint32)&65535)
        lo = weights.copy(); hi = weights.copy()
        lo[tiny] *= np.exp(-2.**-25); hi[tiny] *= np.exp(2.**-25)
    else:
        down = np.nextafter(raw,np.float16(-np.inf)).astype(float)
        up = np.nextafter(raw,np.float16(np.inf)).astype(float)
        lo = np.exp(z+.5*(down-raw)); hi = np.exp(z+.5*(up-raw))
    # Tight lower endpoint of F(i-1) and upper endpoint of F(i): opposing
    # extremes for entries inside and outside each cumulative event.
    a = pick(lo.cumsum(-1))-pick(lo); b = pick(hi.cumsum(-1))
    low = a/(a+hi.sum(-1)-b+pick(hi))
    high = b/(b+lo.sum(-1)-a-pick(lo))
    gap = np.maximum(low-uniform,uniform-high)
    assert gap.max() < 2e-6, ('uniform outside CDF interval',gap.max())
    mass_lo = pick(lo)/(pick(lo)+hi.sum(-1)-pick(hi))
    mass_hi = pick(hi)/(pick(hi)+lo.sum(-1)-pick(lo))
    logp = stats[...,3].astype(float)
    assert ((logp>=np.log(mass_lo)-1e-5)&(logp<=np.log(mass_hi)+1e-5)).all()
    pmin = lo/hi.sum(-1,keepdims=True); pmax = np.minimum(1,hi/lo.sum(-1,keepdims=True))
    h1 = -pmin*np.log(pmin); h2 = -pmax*np.log(pmax)
    hmin = np.minimum(h1,h2).sum(-1)
    hmax = np.where((pmin<=1/np.e)&(pmax>=1/np.e),1/np.e,np.maximum(h1,h2)).sum(-1)
    assert ((stats[...,1]>=hmin-1e-5)&(stats[...,1]<=hmax+1e-5)).all()
    return dict(tokens=ids.size, naive_miss=int(naive.sum()), grip_miss=int(naive[:,6].sum()),
                max_cdf_gap=max(float(gap.max()),0.),max_logp_error=abs(np.log(pick(p))-logp).max(),
                max_entropy_error=abs(-(p*np.log(p)).sum(-1)-stats[...,1]).max())


def test():
    ids = np.tile(np.arange(31744,32000)[:,None],(1,7))
    a = decode(ids,cfg); commands(ids,a)
    u = (ids-31744+.5)/256; z = np.full((*ids.shape,256),1+1/128,dtype=np.float16)
    stats = np.zeros((*ids.shape,5));stats[...,1]=np.log(256);stats[...,3]=-np.log(256)
    for mode in (True,False): assert draws(z,ids,u,stats,mode)['naive_miss']==0
    assert draws(np.full_like(z,68*2.**-24),ids,u,stats,True)['naive_miss']==0
    bad = stats.copy();bad[0,0,3]-=.2
    off_grid = np.full_like(z,1+1/1024); flipped = a.copy(); flipped[64,6]*=-1
    for f,args in [(draws,(off_grid,ids,u,stats,True)),(commands,(ids,flipped)),(draws,(z,ids[::-1],u,stats,False)),
                   (draws,(z,ids,1-u,stats,True)),(draws,(z,ids,u,bad,True))]:
        try: f(*args)
        except AssertionError: continue
        raise AssertionError('corrupt data accepted')


def audit(job):
    train = job in ('expand','breadth','retest_pool')
    index = root/job/'episodes.csv'; digest=sha(index); rows=read(index); assert sha(index)==digest
    assert rows and len({(r['seed'],r['rep' if train else 'arm']) for r in rows})==len(rows)
    results=[]
    for row in rows:
        s=int(row['seed']); replica=int(row['rep']) if train else 0
        arm='base' if train else row['arm']; n=int(row['n'])
        path=root/job/(f'raw/{s}_{replica}.npz' if train else f'test/{s}_{arm}.npz')
        assert sha(path)==row['sha256']
        with np.load(path,allow_pickle=False) as x:
            ids=x['ids']; u=x['u']; assert ids.shape==(n,7)
            np.testing.assert_array_equal(u,np.random.default_rng(100*s+replica).random((n,7)))
            error=commands(ids,x['actions'])
            checks=draws(x['logits'],ids,u,x['stats'],arm=='base')
            results.append(dict(seed=s,rep=replica,arm=arm,manifest=digest,command_error=error,**checks))
    out.mkdir(exist_ok=True);path=out/f'{job}_{len(rows)}.csv'
    if path.exists():assert read(path)==[{k:str(v) for k,v in r.items()} for r in results]
    else:save(path,results)
    print(job,len(rows),[sum(r[k] for r in results) for k in ('tokens','naive_miss','grip_miss')],
          [max(r[k] for r in results) for k in ('max_cdf_gap','max_logp_error','max_entropy_error')],sha(path),flush=True)


if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
    test()
    for job in sys.argv[1:]:
        assert job in ('retest_pool','expand','breadth','balance','eight','branch','tilt_eval','swap_eval','breadth_eval')
        audit(job)
