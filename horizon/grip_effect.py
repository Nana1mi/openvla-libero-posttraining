"""Factorial label interventions on the same frozen gripper features."""
import os
from pathlib import Path
import torch
from grip_factor import inputs, verify, folder, pool, store, read, sha, root
from grip_sign import odds


def effects(pp,nn,pn,np):
    motion=((pn-nn)+(pp-np))/2
    grip=((np-nn)+(pp-pn))/2
    total=pp-nn
    torch.testing.assert_close(total,motion+grip,rtol=0,atol=1e-12)
    return dict(total=total,motion=motion,grip=grip,interaction=(pp-np)-(pn-nn),
                motion_at_n=pn-nn,motion_at_p=pp-np,grip_at_n=np-nn,grip_at_p=pp-pn)


def describe(w,p,l,t):
    def mean(x):return float(w@x)
    a,b=mean(p.clamp_min(0)),mean((-p).clamp_min(0))
    assert abs(a+b-mean(p.abs()))<1e-12 and abs(a-b-mean(p))<1e-12
    return dict(net=a-b,absolute=a+b,up_mass=a,down_mass=b,logit=mean(l),abs_logit=mean(l.abs()),
                up=int((l>1e-8).sum()),down=int((l< -1e-8).sum()),
                aligned=mean(t.abs()*(l*t>0)),always_down=mean((-t).clamp_min(0)),always_up=mean(t.clamp_min(0)))


def unit():
    e=effects(*torch.tensor([[1.,0.,1.,0.],[1.,0.,0.,1.],[0.,0.,1.,-1.],[1.,0.,0.,0.]]).T)
    for key,values in [('motion',[1,0,1,.5]),('grip',[0,1,-1,.5]),('interaction',[0,0,0,1])]:
        assert e[key].tolist()==values


@torch.no_grad()
def run():
    b,keys=inputs();heads,scales=verify(b)
    out=folder/'effects';sources=[Path(__file__),Path('horizon/grip_sign.py'),Path('horizon/grip_partition.py'),
        folder/'weights.csv',folder/'verified.csv',root/'sign/summary.csv']
    assert sha(sources[-1])=='1984163c23df83a50b6da85a211cbea533e3cdbe50acd33cf144ed0dcb3d9b9a'
    tables={'layouts':[],'summary':[],'frames':[]}
    for tag in ('fit','probe'):
        if tag=='probe':
            b,k=pool(1);assert keys.isdisjoint(k)
        seeds=sorted(b['seed'].unique().tolist());assert len(seeds)==8
        z=b['z'][:,6].double();h=b['h'][:,6].double()
        d={a:h@head.T for a,head in heads.items()}
        t=odds(b['pos'][:,6]).sigmoid()-odds(b['neg'][:,6]).sigmoid()
        for mode,scale in [('deployed',scales),('common',dict.fromkeys(d,min(scales.values()))),('full',dict.fromkeys(d,1.))]:
            ls=[odds(z+d[a]*(scale[a]/scales[a])) for a in ('positive','other','motion_only','grip_only')]
            l=effects(*ls);p=effects(*(x.sigmoid() for x in ls))
            info=dict(split=tag,mode=mode)
            for j in range(len(z)):
                tables['frames'].append(dict(**info,seed=int(b['seed'][j]),rep=int(b['rep'][j]),step=int(b['step'][j]),
                    teacher=float(t[j]),**{a:float(x[j]) for a,x in zip(('pp','nn','pn','np'),ls)}))
            for seed in seeds+[None]:
                ix=b['seed']==seed if seed is not None else torch.ones_like(t,dtype=torch.bool)
                groups=6*torch.unique(b['seed'][ix],return_inverse=True)[1]+b['rep'][ix]
                counts=torch.bincount(groups);assert len(counts)==(6 if seed is not None else 48) and counts.min()>0
                w=1/counts[groups].double()/len(counts)
                assert abs(float(w.sum())-1)<1e-12
                for key in p:
                    row=dict(**info,seed=seed if seed is not None else 'all',effect=key,frames=int(ix.sum()),
                             **describe(w,p[key][ix],l[key][ix],t[ix]))
                    tables['summary' if seed is None else 'layouts'].append(row)
                    if seed is None and key=='total' and mode=='deployed':
                        ref,=[r for r in read(sources[-1]) if r['split']==tag]
                        for a,c in [('absolute','tv'),('net','net'),('up','up'),('down','down')]:
                            assert abs(row[a]-float(ref['student_'+c]))<1e-10
                    if seed is None and key in ('total','motion','grip','interaction'):
                        print(tag,mode,key,*(round(row[k],8) for k in ('net','absolute','logit','up','down','aligned')))
    for table,rows in tables.items():store(out,table,rows)
    store(out,'sources',[dict(path=str(f),sha256=sha(f)) for f in sources])


if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1' and torch.get_num_threads()<=2
    unit();run()
