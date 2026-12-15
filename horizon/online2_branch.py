"""CPU diagnostic at the entry to each on-policy pool. Compute gradients only, with no parameter updates."""
from online2_common import *
import torch, original_fit as original
import online2_fit as resumed
assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
arm=sys.argv[1]
assert arm in ('srpo','route')
def measure(round_no):
    first=round_no==1
    teacher_dir=original.tr if first else resumed.tr
    data=original.pool if first else resumed.pool
    trace_file=fit0/(arm+'_trace.csv') if first else home/arm/'fit'/'trace.csv'
    logged=read(trace_file)[0]
    rows=read(teacher_dir/'routes.csv')
    assert len(rows)==32
    for r in rows:assert sha(data/'raw'/(r['seed']+'_'+r['rep']+'.npz'))==r['student']
    for r in read(teacher_dir/'cache.csv'):assert sha(Path(r['file']))==r['sha256']
    x=(original.load if first else resumed.load)(rows,'cpu')
    state=parent(arm)
    w0=torch.zeros_like(state['delta']) if first else state['delta']
    ema=torch.zeros_like(state['ema']) if first else state['ema']
    s,g,d=original.masks(x,arm);n=len(s)
    assert not s.any() and (g|d).all() and d.any()
    old=(x['z'] if first else x['behavior']).float().log_softmax(-1)
    q,h,wt=original.teacher(x,ema,d,arm=='srpo')
    def branch(which):
        w=w0.clone().requires_grad_();offset=0;out=0.
        for i in range(0,n,4096):
            sl=slice(i,min(i+4096,n));cnt=int(d[sl].sum());ix=slice(offset,offset+cnt)
            p=(x['z'][sl].float()+x['h'][sl].float()@w.T).log_softmax(-1)
            value=original.terms(p,old[sl],x['ids'][sl],x['adv'][sl],q[ix],wt[ix],s[sl],g[sl],d[sl])[which]/n
            value.backward();out+=float(value.detach());offset+=cnt
        assert offset==len(wt)
        return w.grad.double(),out
    pg,lp=branch(1);kd,lk=branch(2)
    ng=float(pg.norm());nk=float(kd.norm());combined=float((pg+kd).norm())
    cross=float((pg*kd).sum())
    assert abs(combined**2-ng**2-nk**2-2*cross)<1.e-9
    assert int(logged['tokens'])==n and int(logged['sdpo'])==int(d.sum())
    # Report numerical disagreement with GPU reduction and top-k tie breaking.
    errors=[abs(lp-float(logged['loss_pg'])),abs(lk-float(logged['loss_js'])),abs(combined-float(logged['norm']))]
    print(arm,round_no,'loss/norm errors',errors)
    return dict(arm=arm,round=round_no,step=logged['step'],n=n,pg_tokens=int(g.sum()),
        nonzero_pg=int((g&(x['adv']!=0)).sum()),kd_tokens=int(d.sum()),pg_norm=ng,kd_norm=nk,
        combined_norm=combined,pg_over_norm_sum=ng/(ng+nk),cos=cross/(ng*nk),loss_pg=lp,loss_js=lk,
        err_pg=errors[0],err_js=errors[1],err_norm=errors[2],logged_norm=float(logged['norm']),
        trace_sha=sha(trace_file),routes_sha=sha(teacher_dir/'routes.csv'))
if __name__=='__main__':
    report=[measure(i) for i in (1,2)]
    fixed(home/f'branch_{arm}.csv',report)
    print([(r['round'],r['pg_norm'],r['kd_norm'],r['pg_over_norm_sum'],r['cos']) for r in report])
