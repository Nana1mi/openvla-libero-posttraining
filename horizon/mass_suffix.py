"""Frozen prefix interventions sampled by redistributed old score, never by their outcome."""
from pathlib import Path
import sys,json
import numpy as np
from verify import read,save,sha
from pair_mass import partners,index,source,root as mass
from expand import tasks
from decode_audit import decode

root=Path('horizon/mass_suffix')
per=12


def probabilities(z):
    a=np.exp(z.astype('d')-z.max(-1,keepdims=True))
    return a/a.sum(-1,keepdims=True)


def design():
    assert sha(source)==index and sha(mass/'groups.csv')=='827c36ce1681f8e990e712d309ea4fec9a45ec921a6f0e6b0c33897f2ac6dcba'
    assert sha(Path('horizon/pair_mass.py'))==read(mass/'inputs.csv')[0]['script']
    check={(r['arm'],r['seed'],r['rep']):r for r in read(mass/'verified.csv')}
    groups=read(mass/'groups.csv');assert len(groups)==32
    rows=[];meta=[]
    for j,(r,g) in enumerate(zip(read(source)[:32],groups)):
        assert all(r[k]==g[k] for k in ('task','seed','rep','ok','frames'))
        adv=float(g['adv']);k=int(r['task']);assert k in (0,1)
        if not adv:continue
        p=Path(r['file']);assert sha(p)==r['sha256']
        with np.load(p,allow_pickle=False) as x:
            ix=x['idx'];ids=x['ids'][ix].astype(int)-31744;z=x['logits'][ix].astype('d')
            assert np.array_equal(ix,np.arange(0,len(x['ids']),8))
        for a,method in enumerate(('adjacent','rank')):
            alt=partners(z,ids,method)
            za=np.take_along_axis(z,alt,axis=-1);zb=np.take_along_axis(z,ids[...,None],axis=-1)
            q=.5/(1+np.exp(zb-za))*(alt!=ids[...,None])
            moved=float(q.sum()/(7*len(ix)))
            assert abs(moved-float(check[method,r['seed'],r['rep']]['redistributed']))<1e-10
            assert not q[:,6].any() and moved>0
            rng=np.random.default_rng(631905+2*j+a)
            choices=rng.choice(q.size,size=per,replace=True,p=q.ravel()/q.sum())
            meta.append(dict(task=k,seed=r['seed'],rep=r['rep'],method=method,adv=adv,frames=len(ix),moved=moved,
                             mass=abs(adv)*moved,unique=len(set(choices))))
            for draw,c in enumerate(choices):
                f,d,b=map(int,np.unravel_index(c,q.shape));token=int(alt[f,d,b]);base=int(ids[f,d])
                assert 0<=d<6 and 0<=token<256 and token!=base and q[f,d,b]>0
                if not a:assert abs(token-base)==1
                rows.append(dict(task=k,seed=int(r['seed']),rep=int(r['rep']),method=method,draw=draw,frame=f,
                                 step=int(ix[f]),d=d,b=b,base=base,alt=token,move=float(q[f,d,b]),weight=abs(adv)*moved/per))
    assert len(meta)==56 and len(rows)==672 and len({r['seed'] for r in rows})==7
    return rows,meta


def freeze(name,rows,allow):
    p=root/(name+'.csv')
    if p.exists():assert read(p)==[{k:str(v) for k,v in row.items()} for row in rows]
    else:
        assert allow
        save(p,rows)


def prepare(allow=False):
    rows,meta=design()
    if allow:root.mkdir(exist_ok=True)
    freeze('sample',rows,allow);freeze('strata',meta,allow)
    print('checked',len(rows),'draws',sum(r['unique'] for r in meta),'distinct within strata',sha(root/'sample.csv'))
    return rows


def selected(rows):
    for r in read(source)[:32]:
        sub=[v for v in rows if (v['seed'],v['rep'])==(int(r['seed']),int(r['rep']))]
        if not sub:continue
        assert len(sub)==per*2
        f=[v['frame'] for v in sub];step=[v['step'] for v in sub]
        with np.load(r['file'],allow_pickle=False) as x:
            rgb=x['rgb'][f];logged=x['ids'][step].astype('int64');z=x['logits'][step]
        changed=logged.copy()
        for i,v in enumerate(sub):
            assert logged[i,v['d']]==v['base']+31744
            changed[i,v['d']]=v['alt']+31744
        np.testing.assert_array_equal(np.sum(logged!=changed,1),np.ones(len(sub)))
        yield sub,rgb,logged,changed,z


def main():
    assert sys.argv[1:] in (['--prepare'],['--check'])
    rows=prepare('--prepare' in sys.argv)
    aligned=[]
    for sub,*_ in selected(rows):aligned+=sub
    assert aligned==rows
    print('validated exact single-token replacements and row order')


if __name__=='__main__':main()
