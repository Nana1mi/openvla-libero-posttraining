"""Undo final radial scaling on training features only. No checkpoint is changed."""
from pathlib import Path
import torch
import numpy as np
from verify import read,save,sha
from branch_verify import root,pool,tv,replay


@torch.no_grad()
def main():
    assert not torch.cuda.is_available()
    assert sha(root/'updates.csv')=='4b22d74bc40fc115f94eb5ad379f3de25c0731c2acf99786852450d9fb87f5e2'
    assert sha(pool)=='c16b1d7b5bbc901da54eb67d0e230ebfcdb7afa4b2eec3cc0eb57d631e403794'
    assert sha(root/'teacher.npz')==read(root/'teacher_index.csv')[0]['sha256']
    names=['token','packet']
    weights={r['arm']:r for r in read(root/'weights.csv')}
    scale={r['arm']:float(r['scale']) for r in read(root/'updates.csv')}
    heads=[]
    for a in names:
        p=Path(weights[a]['path'])
        assert sha(p)==weights[a]['sha256']
        heads.append(torch.load(p,map_location='cpu',weights_only=True).double())
    with np.load(root/'teacher.npz',allow_pickle=False) as x:
        batch={k:x[k] for k in ('q','ids','pre','traj','step')}
    sums={}
    for i,r in enumerate(read(pool)[32:]):
        p=Path(r['file']); assert sha(p)==r['sha256']
        ix=batch['traj']==i
        with np.load(p,allow_pickle=False) as x:
            d=x['idx']
            np.testing.assert_array_equal(batch['step'][ix],d)
            np.testing.assert_array_equal(batch['ids'][ix],x['ids'][d])
            h=torch.from_numpy(x['hidden']).double()
            old=torch.from_numpy(x['logits'][d]).double().log_softmax(-1)
        _,_,t,u=replay(torch.from_numpy(batch['q'][:,ix]),torch.from_numpy(batch['ids'][ix]).long()-31744)
        projected=[h@head.T for head in heads]
        for tag,mult in [('saved',[1.,1.]),('before_scale',[1/scale[a] for a in names])]:
            a,b=[(old+m*z).log_softmax(-1) for m,z in zip(mult,projected)]
            def kl(q):return (old.exp()*(old-q)).sum(-1)
            # Relative ordering: is each student closer to its own teacher than its sibling is?
            vals=dict(target=tv(t,u),gap=tv(a,b),old_to_a=kl(a),old_to_b=kl(b),
                      own_tv=(tv(t,a)+tv(u,b))/2,swap_tv=(tv(t,b)+tv(u,a))/2,
                      aligned=((a.exp()-b.exp())*(t-u)).sum(-1))
            for pending in (1,2):
                mask=batch['pre'][ix].sum(1)==2-pending
                if not mask.any():continue
                obj=sums.setdefault((int(r['task']),pending,tag),dict(frames=0,**{k:0. for k in vals}))
                obj['frames']+=int(mask.sum())
                for key,v in vals.items():obj[key]+=float(v[mask].mean(1).sum())
    table=[]
    for (k,pending,tag),v in sorted(sums.items()):
        n=v.pop('frames')
        row=dict(task=k,pending=pending,tag=tag,frames=n,**{key:x/n for key,x in v.items()})
        if tag=='saved':
            ref,=[r for r in read(root/'verified_means.csv') if int(r['task'])==k and int(r['pending'])==pending]
            assert int(ref['frames'])==n and abs(row['gap']-float(ref['fitted_gap']))<1e-9
        table.append(row);print(k,pending,tag,n,row['gap'],row['swap_tv']-row['own_tv'],row['aligned'])
    path=root/'scale_effect.csv'
    if path.exists():assert read(path)==[{k:str(v) for k,v in r.items()} for r in table]
    else:save(path,table)


if __name__=='__main__':main()
