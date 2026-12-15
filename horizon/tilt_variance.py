"""Conditional noise energy at theta=0. No resimulation, no optimizer steps."""
import os
import torch
from tilt import inputs, features, root
from tilt_check import weights
from verify import sha, read, save


@torch.no_grad()
def run():
    weights(); b=inputs(); p=b['z'].double().softmax(-1)
    idx=(b['ids'].long()-31744)[...,None]
    mass=p.gather(-1,idx).squeeze(-1)
    end=p.cumsum(-1).gather(-1,idx).squeeze(-1)
    mid=2*end-mass-1
    raw=2*b['u'].double()-1
    assert ((raw-mid).abs()<=mass+4e-6).all()
    c=-.6*b['w'].double()*b['adv'].double()/7
    rows=[];torch.manual_seed(791306);n=256
    for j in range(7):
        x=features(b['h'][:,j].double())*c[:,None]
        drift=mid[:,j]@x; noise=(raw[:,j]-mid[:,j])@x
        basis=x*mass[:,j,None]
        trace=float(basis.square().sum()/3)
        eps=torch.rand(n,len(c),dtype=torch.float64)*2-1
        samples=(eps@basis).square().sum(-1)
        assert abs(float(samples.mean())-trace)<6*float(samples.std())/n**.5
        reflected=(2*mid[:,j]-raw[:,j])@x
        torch.testing.assert_close(.5*(raw[:,j]@x+reflected),drift,rtol=1e-10,atol=1e-12)
        rows.append(dict(dim=j,signal=float(drift@drift),variance=trace,original_noise=float(noise@noise),
                         mc=float(samples.mean()),se=float(samples.std())/n**.5,cross=float(noise@drift)))
    total={k:sum(r[k] for r in rows) for k in ('signal','variance','original_noise','mc','cross')}
    rows.append(dict(dim='all',**total,se=sum(r['se']**2 for r in rows)**.5))
    for r in rows:
        s=r['signal'];v=r['variance'];d=r['cross'];o=r['original_noise']
        r['conditional_fraction']=v/(s+v);r['cosine']=(s+d)/(s*(s+2*d+o))**.5
        print(r['dim'],r['conditional_fraction'],r['cosine'],r['mc']/v)
    path=root/'initial_variance.csv'
    if path.exists():assert read(path)==[{k:str(v) for k,v in r.items()} for r in rows]
    else:save(path,rows)
    print('verified conditional variance',n,sha(path))


if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1' and torch.get_num_threads()<=2
    run()
