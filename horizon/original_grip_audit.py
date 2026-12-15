"""Verify executed gripper commands and assess sensitivity to storing logits in FP16. CPU only."""
from pathlib import Path
import numpy as np, sys,os
from original_pool import read,fixed,sha
root=Path('horizon/original_eval')
def check(n):
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1' and n in (144,168,192)
    eps=read(root/('episodes.csv' if n==192 else 'episodes_'+str(n)+'.csv'))
    audits=read(root/f'checked_{n}.csv')
    assert len(eps)==len(audits)==n
    data=[]
    for i,(r,c) in enumerate(zip(eps,audits)):
        p=root/'raw'/(r['seed']+'_'+r['arm']+'.npz')
        assert sha(p)==r['sha256']==c['sha256']
        with np.load(p,allow_pickle=False) as x:
            ids=x['ids'][:,6].astype(int)-31744
            u=x['u'][:,6].astype(np.float32).astype(float)
            log=x['logits'][:,6];z=log.astype(float)
            cmd=x['actions'][:,6]
            np.testing.assert_array_equal(cmd,np.where(ids<65,-1,1))
            z-=z.max(1,keepdims=True)
            prob=np.exp(z);prob/=prob.sum(1,keepdims=True)
            replay=np.minimum((prob.cumsum(1)<u[:,None]).sum(1),255)
            misses=ids!=replay
            assert int(misses.sum())==int(c['grip_miss'])
            diff=(ids<65)!=(replay<65)
            lo=np.exp(z+.5*(np.nextafter(log,np.float16(-np.inf)).astype(float)-log))
            hi=np.exp(z+.5*(np.nextafter(log,np.float16(np.inf)).astype(float)-log))
            amin=lo[:,:65].sum(1);amax=hi[:,:65].sum(1)
            lower=amin/(amin+hi[:,65:].sum(1));upper=amax/(amax+lo[:,65:].sum(1))
            uncertain=(u>=lower-2.e-6)&(u<=upper+2.e-6)
            wrong=((ids<65)&(u>upper+2.e-6))|((ids>=65)&(u<lower-2.e-6))
            assert not wrong.any()
            # A second check from logged FP32 sampled mass, independent of CDF rounding.
            mass=np.exp(x['stats'][:,6,3].astype(float))
            ix=np.arange(len(ids))
            mlo=lo[ix,ids]/(lo[ix,ids]+hi.sum(1)-hi[ix,ids])
            mhi=hi[ix,ids]/(hi[ix,ids]+lo.sum(1)-lo[ix,ids])
            assert ((mass>=mlo*np.exp(-1e-5))&(mass<=mhi*np.exp(1e-5))).all()
            data.append(dict(row=i,sha256=c['sha256'],steps=len(ids),token_miss=int(misses.sum()),
                physical_miss=int(diff.sum()),uncertain=int(uncertain.sum()),inconsistent=int(wrong.sum()),
                miss_times=' '.join(map(str,np.flatnonzero(misses))),ambiguous_times=' '.join(map(str,np.flatnonzero(uncertain)))))
    if n==192:assert read(root/'grip_144.csv')==[{k:str(v) for k,v in r.items()} for r in data[:144]]
    fixed(root/f'grip_{n}.csv',data)
    print('totals',n,{k:sum(x[k] for x in data) for k in ('steps','token_miss','physical_miss','uncertain','inconsistent')})
if __name__=='__main__':check(int(sys.argv[1]))
