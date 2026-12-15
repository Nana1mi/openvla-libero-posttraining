"""Recompute only the post-hoc join. Preserve the first failed log."""
from original_diagnostics import read, fixed, out, Path, np
def compare():
    t=Path('horizon/original_correction')
    p=read(t/'pairs.csv');cells=read(out/'candidate_states.csv')
    x=[];y=[]
    for r in p:
        b,=[a for a in cells if all(a[k]==r[k] for k in ('seed','rep','t'))]
        assert set(r)&set(b)=={'seed','rep','t'}
        x.append({**r,**b})
    fixed(out/'correction_join.csv',x)
    for s in ['all']+sorted({r['seed'] for r in x}):
        a=[r for r in x if s in ('all',r['seed'])]
        w=np.array([float(r['raw_weight']) for r in a])
        for k in ('ok','target','end','retained'):
            v=np.array([int(r[k]) for r in a])
            y.append(dict(seed=s,metric=k,n=len(v),changed=sum(int(r['changed']) for r in a),wins=int((v>0).sum()),
                          losses=int((v<0).sum()),ties=int((v==0).sum()),mean=v.mean(),weighted=np.average(v,weights=w)))
    fixed(out/'correction_summary.csv',y)
    print('verified correction association',len(x))

if __name__=='__main__':compare()
