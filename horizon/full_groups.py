"""Build weights and normalized advantages before applying any outcome filter."""
import numpy as np
from pathlib import Path
from verify import read,save,sha
from expand import root,repeats,check

def group(rows,expected):
    assert len(rows)==expected
    assert len({(r['task'],r['seed'],r['initial']) for r in rows})==1
    assert [int(r['rep']) for r in rows]==list(range(expected))
    y=np.array([int(r['ok']) for r in rows],dtype=float)
    assert np.isin(y,[0,1]).all()
    adv=(y-y.mean())/(y.std()+1e-8)
    assert abs(adv.sum())<1e-6
    if y.min()==y.max():assert not adv.any()
    return adv

def prepare(table,expected,loader):
    groups=sorted({(int(r['task']),int(r['seed'])) for r in table})
    assert len(table)==expected*len(groups) and len({s for _,s in groups})==len(groups)
    parts=[];summary=[]
    for i,(k,s) in enumerate(groups):
        rows=sorted([r for r in table if int(r['seed'])==s],key=lambda r:int(r['rep']))
        adv=group(rows,expected)
        for j,r in enumerate(rows):
            d=loader(r,k,s,j);n=len(d['h']);y=int(r['ok']);assert n>0
            assert d['ids'].shape==(n,7) and d['z'].shape==(n,7,256) and d['h'].shape==(n,7,4096)
            assert (d['ids']>=31744).all() and (d['ids']<32000).all()
            d.update({name:np.full(n,value) for name,value in dict(task=k,seed=s,traj=i*expected+j,y=y,adv=adv[j],w=1/(len(table)*n)).items()})
            parts.append(d);summary.append(dict(task=k,seed=s,rep=j,ok=y,adv=adv[j],frames=n,weight=d['w'].sum()))
    b={name:np.concatenate([p[name] for p in parts]) for name in parts[0]}
    assert abs(b['w'].sum()-1)<1e-8 and abs((b['adv']*b['w']).sum())<1e-7
    return b,summary

def full_episode(row,k,s,j):
    p=Path(row['file']);assert p==root/'raw'/f'{s}_{j}.npz'
    assert row=={name:str(v) for name,v in check(p,k,s,j).items()}
    with np.load(p) as x:
        ix=x['idx'];return dict(h=x['hidden'],z=x['logits'][ix],ids=x['ids'][ix],step=ix,pre=x['pre'][ix])

def historical():
    folder=Path('pcsd/segment');assert sha(folder/'manifest.csv')=='3e5ff9737c313faa54e5069a49bb6ca846868d637bd9a01f5e7244abc42d66f8'
    hashes={r['file']:r['sha256'] for r in read(folder/'manifest.csv')}
    refs=read(folder/'groups.csv');table=[]
    for r in refs:
        s=int(r['seed']);j=int(r['rep']);p=folder/'raw'/f'r{s}_{j}.npz'
        assert sha(p)==hashes[str(p)]
        with np.load(p) as x:
            table.append(dict(task=int(s>=91300),seed=s,rep=j,initial=str(x['sig']),ok=int(x['ok']),file=str(p)))
    def cached(r,k,s,j):
        with np.load(r['file']) as x:
            ix=x['idx'];return dict(h=x['hidden'],z=x['logits'][ix],ids=x['ids'][ix],step=ix,pre=x['pre'][ix])
    b,rows=prepare(table[::-1],6,cached)
    assert len(rows)==48 and len(b['h'])==960 and b['y'].sum()==736
    for new,old in zip(rows,refs):
        assert int(old['seed'])==new['seed'] and int(old['rep'])==new['rep'] and float(old['success'])==new['ok']
        assert int(old['steps'])==new['frames'] and abs(new['adv']-float(old['adv']))<1e-8
        assert abs(new['weight']-1/48)<1e-8
    for labels in ([0,0,0,0],[1,1,1,1],[0,1,1,1],[0,1,0,1]):
        fake=[dict(task=0,seed=0,initial='fixed',rep=i,ok=y) for i,y in enumerate(labels)]
        adv=group(fake,4)
        if 0<sum(labels)<4:
            assert (adv[np.array(labels)==0]<0).all() and (adv[np.array(labels)==1]>0).all()
        for bad in (fake[:-1],fake[:3]+fake[:1],fake[:3]+[dict(fake[3],initial='wrong')]):
            try:group(bad,4)
            except AssertionError:continue
            raise AssertionError('corrupt group accepted')
    print('passed: 48 archived continuations, 960 frames, all original advantages; 4-way groups and rejected malformed groups')

if __name__=='__main__':
    import sys
    if '--test' in sys.argv:historical()
    else:
        assert (root/'audit.csv').exists()
        table=read(root/'episodes.csv');assert len(table)==64
        b,rows=prepare(table,repeats,full_episode);save(root/'groups.csv',rows)
        print('full groups',len(rows),'frames',len(b['h']),'mixed layouts',len(set(b['seed'][b['adv']!=0])))
