"""Follow-up with eleven arms and a common layout cluster for the two subsets."""
from pathlib import Path
import sys
import torch
import verify,decode_audit
from verify import sha,read,save
from balance_audit import paired
from eight import root,names

spec=[(k,list(range(101100+k*100,101104+k*100))) for k in range(3)]
comparisons=[('fwd','rev'),('scaled','rev'),('fwd','teacher'),('fwd','sft'),('fwd','base'),('scaled','base')]

def weights():
    assert sha(root/'weights.csv')=='fe1faa03a53c970a33ee789474451495af07f6f4cf799602f632c168f60c3501'
    assert sha(root/'matches.csv')=='753cfce7a17a399698c1b35cb572bccc5b91a27a7c85c784e2f9bd6d4e94e6d1'
    assert sha(root/'resampled.csv')=='0062fc77c576613548977e332217d5a6a990ccaf31bd496969da07901d23bc58'
    rows=read(root/'weights.csv');assert [r['arm'] for r in rows]==names[1:]
    heads={'base':torch.zeros(256,4096)}
    for r in rows:
        p=Path(r['path']);assert sha(p)==r['sha256']
        heads[r['arm']]=torch.load(p,map_location='cpu',weights_only=True)
    for r in read(root/'matches.csv'):
        g=r['group'];alpha=float(r['alpha']);assert 0<alpha<1
        torch.testing.assert_close(heads[g+'_scaled'],alpha*heads[g+'_fwd'],atol=0,rtol=0)
    out=torch.stack([heads[a] for a in names]);assert out.shape==(11,256,4096) and torch.isfinite(out).all()
    return out

def contrast(d,left,right):
    return [d[g+'_'+left]-d['base' if right=='base' else g+'_'+right] for g in ('orig','draw')]

def analyze(rows):
    data={};summary=[];details=[]
    for row in rows:
        s=int(row['seed']);a=row['arm'];assert a not in data.setdefault(s,{})
        data[s][a]=int(row['ok'])
    assert set(data)=={s for _,seeds in spec for s in seeds} and all(set(d)==set(names) for d in data.values())
    for a,b in comparisons:
        for s,d in data.items():
            orig,draw=contrast(d,a,b);details.append(dict(left=a,right=b,seed=s,orig=orig,draw=draw))
        for group,tasks in [('source',[0,1]),('transfer',[2]),('all',[0,1,2]),('task0',[0]),('task1',[1])]:
            v=[contrast(data[s],a,b) for k,seeds in spec if k in tasks for s in seeds]
            summary.append(dict(group=group,left=a,right=b,**paired(*zip(*v))))
    return summary,details

def check():
    weights();fake=[dict(seed=s,arm=a,ok=int(a in ('orig_fwd','base'))) for _,ss in spec for s in ss for a in names]
    table,detail=analyze(fake);assert len(table)==30 and len(detail)==72
    assert table[0]['delta']==.5 and table[0]['net_A']==8 and table[0]['net_B']==0 and table[0]['p_signflip']==2/256
    assert next(r for r in table if r['left']=='fwd' and r['right']=='base' and r['group']=='all')['delta']==-.5
    for bad in [fake[:-1],fake+[fake[-1]]]:
        try:analyze(bad)
        except AssertionError:continue
        raise AssertionError('accepted malformed group')
    print('passed eleven frozen arms, scaling, source and transfer contrasts, shared-layout clustering and missing/duplicate rejection')

def audit():
    weights();partial='--partial' in sys.argv
    verify.panels['eight']=(101100,names);verify.audit('eight',partial);decode_audit.main('eight')
    rows=read(root/'episodes.csv');assert len(rows)%22==0
    for earlier in ('curve','rep','transfer','balance'):
        prev=read(Path('horizon')/earlier/'episodes.csv')
        for key in ('seed','layout','initial'):assert not {r[key] for r in rows}&{r[key] for r in prev}
    if partial:return
    table,detail=analyze(rows);save(root/'clustered.csv',table);save(root/'layout_contrasts.csv',detail)
    for r in table:
        if r['group']=='source':print(r)

if __name__=='__main__':
    if '--check' in sys.argv:check()
    elif '--audit' in sys.argv:audit()
    else:
        from rep import run_panel
        run_panel(root,names,weights().cuda(),spec,2)
