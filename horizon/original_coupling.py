"""Fixed-prefix disagreement under a common uniform. Training data only, CPU."""
import os,torch,numpy as np
from pathlib import Path
from original_pool import fixed,read,sha,root as pool
from original_fit import arms,root as fit
from draw_check import decode,cfg
out=Path('horizon/original_evidence')

def gap(x,y):
    # Inputs are CDF upper endpoints, one per category.
    hi=np.minimum(x,y)
    last=np.maximum(x,y)
    overlap=hi[:,0]+np.maximum(0,hi[:,1:]-last[:,:-1]).sum(1)
    return np.maximum(0,1-overlap)

def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
    torch.set_num_threads(2)
    p=np.array([[.6,.75,1],[.9,.9,1]])
    q=np.array([[.35,.5,1],[0,.1,1]])
    np.testing.assert_allclose(gap(p,p),[0.,0.],atol=1.e-12)
    np.testing.assert_allclose(gap(p,q),[.4,.9])
    lookup=decode(np.tile(np.arange(31744,32000)[:,None],(1,7)),cfg)
    for j in range(7):
        assert np.array_equal(np.flatnonzero(np.diff(lookup[:,j])!=0),np.arange(1,255) if j!=6 else [64])
    w={};rows=[];stats=read(fit/'updates.csv')
    for r in stats:
        f=Path(r['path']);assert sha(f)==r['sha256']
        w[r['arm']]=torch.load(f,map_location='cpu',weights_only=True)['delta']
    assert list(w)==arms
    src=[Path(__file__).resolve(),fit/'updates.csv',pool/'episodes.csv',Path('native/policy.py'),Path('horizon/decode_audit.py')]
    fixed(out/'coupling_sources.csv',[dict(file=str(f.relative_to(Path.cwd())) if f.is_absolute() else str(f),sha256=sha(f)) for f in src])
    for r in read(pool/'episodes.csv'):
        f=Path(r['file']);assert sha(f)==r['sha256']
        with np.load(f,allow_pickle=False) as x:
            z=torch.from_numpy(x['logits']).reshape(-1,256).float()
            h=torch.from_numpy(x['hidden']).reshape(-1,4096).float()
            u=x['u'].astype(np.float32).astype(float).reshape(-1,1)
            def pred(a):
                raw=z if a=='base' else z+h@w[a].T
                prob=raw.double().log_softmax(-1).exp().numpy()
                return prob,prob.cumsum(1)
            s,cf=pred('srpo')
            for a in ['base','sft','grpo','sdpo','route']:
                b,cb=pred(a)
                tv=.5*np.abs(s-b).sum(1);token=gap(cf,cb)
                phys=gap(cf[:,1:],cb[:,1:])
                phys[6::7]=np.abs(cf[6::7,64]-cb[6::7,64])
                assert np.all(tv<=token+1e-10) and np.all(phys<=token+1e-10)
                id_b=np.minimum((cb<u).sum(1),255).reshape(-1,7)
                id_f=np.minimum((cf<u).sum(1),255).reshape(-1,7)
                if a=='base':np.testing.assert_array_equal(id_b+31744,x['ids'])
                ch=decode(id_b+31744,cfg)!=decode(id_f+31744,cfg)
                rows.append(dict(seed=r['seed'],rep=r['rep'],task=r['task'],ok=r['ok'],contrast='srpo-'+a,n=len(b),tv=tv.mean(),
                  token=token.mean(),control=phys.mean(),grip=phys[6::7].mean(),argmax=int((b.argmax(1)!=s.argmax(1)).sum()),
                  sampled_token=int((id_b!=id_f).sum()),sampled_control=int(ch.sum()),sampled_grip=int(ch[:,6].sum())))
    assert len(rows)==160
    fixed(out/'coupling_rows.csv',rows)
    ref=read(out/'paired_summary.csv')
    table=[]
    for g in ['all','success','failure']:
        for a in ['base','sft','grpo','sdpo','route']:
            name='srpo-'+a
            entries=[r for r in rows if r['contrast']==name and (g=='all' or (g=='success')==bool(int(r['ok'])))]
            n=sum(r['n'] for r in entries)
            t=dict(group=g,contrast=name,n=n,**{k:sum(r[k]*r['n'] for r in entries)/n for k in ('tv','token','control','grip')},
                   **{k:sum(r[k] for r in entries) for k in ('argmax','sampled_token','sampled_control','sampled_grip')})
            if a in ('grpo','sdpo','route'):
                k,=[x for x in ref if x['contrast']==name and x['group']==g]
                assert abs(t['tv']-float(k['tv']))<1e-9 and abs(t['argmax']-float(k['flip'])*n)<1e-6
            table.append(t)
    fixed(out/'coupling.csv',table)
    print('verified',len(rows),len(table),table[4])
if __name__=='__main__':main()
