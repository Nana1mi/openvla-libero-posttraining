"""Retrain matched reverse-KL heads, withholding one whole layout from both losses."""
from pathlib import Path
import time
import torch
from coverage_probe import load,sets,kl
from rep import distill,sha,save,records

folder=Path('horizon/layout_cv')

def data():
    pool={}
    for s,k,keys,d in load(sets[0]):
        assert s not in pool and len(keys)==len(d['y'])
        d={name:d[name].float() for name in ('h','z','pos','y','rep')}
        d['w']=torch.zeros_like(d['y'])
        for rep in range(6):
            mask=d['rep']==rep
            assert mask.any() and len(d['y'][mask].unique())==1
            d['w'][mask]=1./(6*int(mask.sum()))
        assert abs(d['w'].sum().item()-1.)<1e-5
        pool[s]=d
    return pool

def fit(pool,hold,mode):
    use=[key for key in pool if key!=hold];assert hold not in use
    b={name:torch.cat([pool[key][name] for key in use]) for name in pool[use[0]]}
    b['w']/=len(use);assert abs(b['w'].sum().item()-1.)<1e-5
    selected=b['y'].bool() if mode=='soft_success' else b['y']>=0
    stem=f'{hold}_{mode}';path=folder/f'{stem}.pt'
    if path.exists():
        row,=records(folder/f'{stem}_sha.csv');assert sha(path)==row['sha256']
        return torch.load(path,map_location='cpu',weights_only=True)
    out=distill(b,selected,stem,folder);tmp=path.with_suffix('.part');torch.save(out,tmp)
    save(folder/f'{stem}_sha.csv',[dict(hold=hold,arm=mode,layouts=len(use),rows=len(selected),selected=int(selected.sum()),sha256=sha(tmp))]);tmp.replace(path)
    return out

@torch.no_grad()
def evaluate(d,a,b):
    z=d['z'].double();q=d['pos'].double().log_softmax(-1)
    allp,okp=[(z+(d['h']@w.T).double()).log_softmax(-1) for w in (a,b)]
    return dict(teacher_gain=kl(okp,q)-kl(allp,q),tv=.5*(allp.exp()-okp.exp()).abs().sum(-1).mean(1),
                success_all=kl(okp,allp),mode_change=(allp.argmax(-1)!=okp.argmax(-1)).double().mean(1))

def main():
    folder.mkdir(exist_ok=True);t=time.monotonic();pool=data();rows=[];checks=[]
    mixed=[s for s,d in pool.items() if not d['y'].bool().all()];assert mixed==[91200,91202,91305,91306]
    reference={r['arm']:r for r in records(Path('horizon/rep/weights.csv'))}
    full=[]
    for mode in ('opsd','soft_success'):
        ref=reference[mode];p=Path(ref['path']);assert sha(p)==ref['sha256']
        gpu=torch.load(p,map_location='cpu',weights_only=True);cpu=fit(pool,0,mode)
        relative=float((gpu-cpu).norm()/gpu.norm());print('CPU fidelity',mode,relative)
        checks.append(dict(mode=mode,relative_l2=relative,max_abs=float((gpu-cpu).abs().max())))
        save(folder/'fidelity.csv',checks);assert relative<.002
        full.append(cpu)
    for hold in mixed:
        trained=[fit(pool,hold,m) for m in ('opsd','soft_success')];d=pool[hold]
        for split,heads in [('in',full),('out',trained)]:
            values=evaluate(d,*heads)
            for y in (0,1):
                mask=d['y']==y;w=d['w'][mask].double();w/=w.sum()
                row=dict(seed=hold,split=split,success=y,frames=int(mask.sum()),
                         **{k:float((v[mask]*w).sum()) for k,v in values.items()})
                rows.append(row);print(row)
        save(folder/'folds.csv',rows)
    avg=[]
    for split in ('in','out'):
        for y in (0,1):
            sub=[r for r in rows if r['split']==split and r['success']==y];assert len(sub)==4
            avg.append(dict(split=split,success=y,layouts=len(sub),positive=sum(r['teacher_gain']>0 for r in sub),**{k:sum(r[k] for r in sub)/len(sub) for k in values}))
    save(folder/'summary.csv',avg);print('done',avg,'seconds',time.monotonic()-t)

if __name__=='__main__':main()
