"""Fresh closed-loop comparison of full-path replay vs matched shrinkage."""
import sys
from pathlib import Path
import torch
import verify,decode_audit
from verify import read,save,sha
from guard_match import names,locked,root

spec=[(k,list(range(103100+100*k,103104+100*k))) for k in range(3)]

def weights():
    assert sha(root/'weights.csv')=='cbb35da643bd0b643300c7b6d305b5c55f30c374c603c7a5688fa2fee465dd37'
    assert sha(root/'matched.csv')=='8757e8e759c6675f3ab7549792f49448e9f43ac74e62c9249bd3e8ee9deb3dcf'
    table=read(root/'weights.csv');assert [r['arm'] for r in table]==names[1:]
    heads,source=locked();heads['base']=torch.zeros(256,4096)
    match=read(root/'matched.csv');alpha,={float(r['scale']) for r in match}
    assert 0<alpha<1 and len(match)==30
    same=[r for r in match if r['split']=='calibrate'];assert len(same)==14
    assert abs(sum(float(r['kl'])-float(r['matched']) for r in same)/14)<1e-6
    heads['matched']=alpha*heads['fwd']
    for r in table:
        a=r['arm'];p=Path(r['path']);assert sha(p)==r['sha256']
        if a!='matched':assert source[a]==r
        else:torch.testing.assert_close(heads[a],torch.load(p,map_location='cpu',weights_only=True),atol=0,rtol=0)
    out=torch.stack([heads[a] for a in names]);assert out.shape==(8,256,4096) and torch.isfinite(out).all()
    return out

def audit():
    partial='--partial' in sys.argv;weights();verify.panels['prefix_guard']=(103100,names)
    verify.audit('prefix_guard',partial);decode_audit.main('prefix_guard');rows=read(root/'episodes.csv')
    assert len(rows)%16==0
    for earlier in ('rep','curve','transfer','balance','eight','prefix_paths'):
        prev=read(Path('horizon')/earlier/'episodes.csv')
        for key in ('seed','layout','initial'):assert not {r[key] for r in rows}&{r[key] for r in prev}
    if partial:return
    table=[r for r in read(root/'pairs.csv') if r['arm']=='kl' and r['reference']=='matched']
    assert len(table)==5;save(root/'primary.csv',table);print(table)

if __name__=='__main__':
    if '--check' in sys.argv:print('guard preflight',weights().shape,names,spec)
    elif '--audit' in sys.argv:audit()
    else:
        from rep import run_panel
        run_panel(root,names,weights().cuda(),spec,2)
