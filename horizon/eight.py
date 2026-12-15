"""Sensitivity to the successful continuation sampled at each of eight training layouts."""
from pathlib import Path
import numpy as np
import torch
import curve
from verify import sha,read,save
from match_drift import traces
from coverage_probe import digest

root=Path('horizon/eight')
source=Path('horizon/curve')
methods=['sft','rev','teacher','fwd','scaled']
names=['base']+[g+'_'+a for g in ('orig','draw') for a in methods]

def select():
    path=source/'selection.csv';assert sha(path)=='35a4afe3972aace6d0f87e5c1e1b2ca029f197a5f5e76f7fd382925900946759'
    assert sha(curve.previous/'manifest.csv')==curve.manifest
    hashes={r['file']:r['sha256'] for r in read(curve.previous/'manifest.csv')}
    rng=np.random.default_rng(891731);rows=[];draw=[]
    for r in read(path):
        s=int(r['seed']);j=int(r['rep']);p=curve.previous/'raw'/f't{s}.npz'
        assert sha(p)==r['sha256']==hashes[str(p)]
        with np.load(p) as x:
            reps=np.unique(x['rep'][x['y']==1]);assert j in reps and len(reps)==int(r['success_pool'])
            eligible=[int(v) for v in reps if v//2!=j//2]
            if not eligible:
                assert s==91305;eligible=[int(v) for v in reps if v!=j]
            other=int(rng.choice(eligible));ix=x['rep']==other
            assert other!=j and x['y'][ix].all() and x['seed']==s
            assert (x['pre'][ix][:,int(x['target'])+9]==0).all()
            data={k:x[k][ix] for k in ('h','ids','z','pos')};data['w']=np.ones(ix.sum())/ix.sum()
            draw.append(data);keys=[]
            for v in (j,other):
                f=curve.previous/'raw'/f'r{s}_{v}.npz';assert sha(f)==hashes[str(f)]
                with np.load(f) as raw:
                    assert int(raw['ok'])==1
                    ids=raw['ids'][raw['idx']];np.testing.assert_array_equal(ids,x['ids'][x['rep']==v])
                    keys.append({digest(img,tokens) for img,tokens in zip(raw['rgb'],ids)})
            rows.append(dict(seed=s,task=r['task'],orig=j,draw=other,same_segment=int(j//2==other//2),
                             common_prefix_keys=len(keys[0]&keys[1]),frames=ix.sum(),eligible=len(eligible)))
    assert len(rows)==8 and sum(r['same_segment'] for r in rows)==1
    save(root/'resampled.csv',rows);return draw

def keep(arm,head):
    f=root/'ck'/f'{arm}.pt'
    if f.exists():torch.testing.assert_close(head,torch.load(f,map_location='cpu',weights_only=True),atol=0,rtol=0)
    else:
        tmp=f.with_suffix('.part');torch.save(head,tmp);tmp.replace(f)
    return dict(arm=arm,path=str(f),sha256=sha(f))

def fit():
    (root/'ck').mkdir(parents=True,exist_ok=True);curve.root=root
    orig=curve.select();assert read(root/'selection.csv')==read(source/'selection.csv')
    assert sha(source/'weights.csv')=='26757c7c61ab2b4ff79add9995754bc9387d4be3c205503fd4ab5f22cefc45c0'
    prior={r['arm']:r for r in read(source/'weights.csv')}
    records=[];metrics=[];heads={}
    for tag,pool in [('orig',orig),('draw',select())]:
        for mode in methods[:-1]:
            a=tag+'_'+mode
            if tag=='orig' and mode!='teacher':
                r=prior[mode+'8'];p=Path(r['path']);assert sha(p)==r['sha256']
                w=torch.load(p,map_location='cpu',weights_only=True);records.append(dict(r,arm=a))
            else:
                b={k:torch.tensor(np.concatenate([d[k] for d in pool]),dtype=torch.float32)
                   for k in pool[0] if mode!='sft' or k!='pos'}
                b['w']/=8
                if 'pos' not in b:b['pos']=b['z']
                w,row=curve.train(b,mode,a);metrics.append(row);records.append(keep(a,w))
            heads[a]=w
    save(root/'updates.csv',metrics);save(root/'unscaled.csv',records)
    return heads,records

@torch.no_grad()
def match(heads,records):
    # Only calibrate fwd vs rev. Never tune against the eventual task outcome.
    cache=[];matches=[]
    for s,_,h,z in traces():
        lp=z.log_softmax(-1);cache.append((s,lp,lp.exp(),{a:(h@v.T).double() for a,v in heads.items() if a.endswith(('_rev','_fwd'))}))
    def drift(a,split,alpha=1.):
        return float(np.mean([float((p*(lp-(lp+alpha*d[a]).log_softmax(-1))).sum(-1).mean())
                              for s,lp,p,d in cache if s%2==split]))
    for g in ('orig','draw'):
        rev,fwd=g+'_rev',g+'_fwd';target=drift(rev,0);assert 0<target<drift(fwd,0)
        lo,hi=0.,1.
        for _ in range(21):
            m=(lo+hi)/2
            if drift(fwd,0,m)<=target:lo=m
            else:hi=m
        assert abs(drift(fwd,0,lo)-target)<1e-8
        records.append(keep(g+'_scaled',lo*heads[fwd]));matches.append(dict(group=g,alpha=lo,fit_rev=target,
            fit_fwd=drift(fwd,0),fit_scaled=drift(fwd,0,lo),check_rev=drift(rev,1),check_fwd=drift(fwd,1),check_scaled=drift(fwd,1,lo)))
        print(matches[-1],flush=True)
    records.sort(key=lambda r:names.index(r['arm']));assert [r['arm'] for r in records]==names[1:]
    save(root/'matches.csv',matches);save(root/'weights.csv',records)
    print('eight prepared',sha(root/'weights.csv'),sha(root/'matches.csv'),flush=True)

if __name__=='__main__':
    assert not (root/'weights.csv').exists(),'locked; use a separate directory for regeneration'
    match(*fit())
