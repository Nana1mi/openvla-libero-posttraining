"""Recompute drift and teacher agreement from saved factors in float64."""
import os
import numpy as np
import torch
from pathlib import Path
from readout import root,dataset,full_heads,methods,shift,initial
from verify import read,sha,save


def heads():
    out=full_heads();updates=read(root/'updates.csv')
    assert [r['name'] for r in updates]==[a+'_'+m for a in ('lora','silu') for m in methods]
    for rec in read(root/'source.csv'):assert sha(Path(rec['path']))==rec['sha256']
    for r in updates:
        name=r['name'];p=root/(name+'.pt');t=root/(name+'.csv')
        assert sha(p)==r['sha256'] and sha(t)==r['trace'] and int(r['params'])==139264
        assert int(r['init'])==470271 and float(r['lr'])==.0005 and int(r['steps'])==64
        trace=read(t);assert [int(v['step']) for v in trace]==list(range(65))
        assert float(trace[0]['kl'])==float(trace[0]['norm_b'])==0
        assert abs(float(initial()[0].detach().norm())-float(trace[0]['norm_a']))<1e-6
        params=torch.load(p,weights_only=True,map_location='cpu')
        assert params['a'].shape==(32,4096) and params['b'].shape==(256,32)
        for k,v in params.items():
            assert v.dtype==torch.float32 and torch.isfinite(v).all() and not v.requires_grad
            assert abs(float(v.norm())-float(r['norm_'+k]))<1e-6
        out[name]=params
    return out,updates


def projected(h,name,p):
    if 'delta' in p:return h.double()@p['delta'].double().T
    u=h.double()@p['a'].double().T
    if name.startswith('silu_'):u=u*torch.sigmoid(u)
    out=u@p['b'].double().T
    torch.testing.assert_close(out,shift(h,name.split('_')[0],p).double(),rtol=.0005,atol=.0001)
    return out


def avg(part,key):
    seeds=sorted({r['seed'] for r in part})
    return float(np.mean([np.mean([r[key] for r in part if r['seed']==s]) for s in seeds]))


def immutable(name,rows):
    path=root/(name+'.csv')
    if path.exists():assert read(path)==[{k:str(v) for k,v in r.items()} for r in rows]
    else:save(path,rows)


@torch.no_grad()
def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1' and torch.get_num_threads()<=2
    weights,updates=heads();detail=[];summary=[];pairs=[]
    for which,tag in enumerate(('fit','probe')):
        b,keys=dataset(which)
        if not which:trained=keys
        else:assert not keys.intersection(trained)
        z=b['z'].double();lp=z.log_softmax(-1);q=b['pos'].double().log_softmax(-1)
        assert torch.isfinite(q).all() and torch.isfinite(lp).all()
        ids=b['ids'].long().unsqueeze(-1)-31744
        def divergence(a,c):return (a.exp()*(a-c)).sum(-1)
        for name,p in weights.items():
            cur=(z+projected(b['h'],name,p)).log_softmax(-1)
            drift=divergence(lp,cur);fit=divergence(cur,q)
            values=dict(kl=drift,tv=(lp.exp()-cur.exp()).abs().sum(-1)/2,teacher=fit,
                        gain=divergence(lp,q)-fit,logp=(cur-lp).gather(-1,ids).squeeze(-1))
            if not which:
                actual=float(b['w'].double()@drift.mean(1));assert 0<actual<=.006001
                if not name.startswith('full'):
                    row,=[r for r in updates if r['name']==name]
                    assert abs(actual-float(row['kl']))<1e-6
            for seed in b['seed'].unique():
                for j in range(6):
                    mask=(b['seed']==seed)&(b['rep']==j);y=b['y'][mask].unique();assert len(y)==1
                    for axis,sl in [('all',slice(None)),('xyz',slice(3)),('rot',slice(3,6)),('grip',slice(6,7))]:
                        detail.append(dict(pool=tag,seed=int(seed),rep=j,ok=int(y.item()),frames=int(mask.sum()),
                                           name=name,axis=axis,**{k:float(v[mask,sl].mean()) for k,v in values.items()}))
            for part,y in [('all',None),('ok',1),('fail',0)]:
                rows=[r for r in detail if r['pool']==tag and r['name']==name and r['axis']=='all' and (y is None or y==r['ok'])]
                summary.append(dict(pool=tag,name=name,part=part,layouts=len({r['seed'] for r in rows}),n=len(rows),
                                    **{k:avg(rows,k) for k in values}))
        for kind in ('full','lora','silu'):
            for y in (0,1):
                for seed in sorted({r['seed'] for r in detail if r['pool']==tag and r['ok']==y}):
                    use=[r for r in detail if r['pool']==tag and r['ok']==y and r['seed']==seed and r['axis']=='all']
                    gap=avg([r for r in use if r['name']==kind+'_soft_success'],'teacher')-avg([r for r in use if r['name']==kind+'_opsd'],'teacher')
                    pairs.append(dict(pool=tag,kind=kind,ok=y,seed=seed,gain=gap))
                gains=[r['gain'] for r in pairs if r['pool']==tag and r['kind']==kind and r['ok']==y]
                print(tag,kind,y,'layouts',len(gains),'gain',np.mean(gains),'wins',sum(x>0 for x in gains))
    assert len(detail)==2*9*48*4 and len(summary)==54
    immutable('details',detail);immutable('summary',summary);immutable('layouts',pairs)
    print('readout verified',sha(root/'summary.csv'))


if __name__=='__main__':main()
