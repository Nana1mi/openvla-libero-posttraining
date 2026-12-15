"""Pair inference by physical layout, with both training splits in the same cluster."""
import itertools,sys
from pathlib import Path
import numpy as np
import verify,decode_audit
from verify import read,save,sha

folder=Path('horizon/balance')
names=['base']+[g+'_'+m for g in ('A','B') for m in ('sft','teacher','full','shared','balanced','scaled')]

def paired(a,b):
    assert len(a)==len(b) and 0<len(a)<=12
    v=np.array([a,b],dtype=int);assert np.isin(v,[-1,0,1]).all()
    summed=v.sum(0);nz=summed[summed!=0];observed=abs(int(summed.sum()))
    tail=sum(abs(sum(i*j for i,j in zip(sign,nz)))>=observed for sign in itertools.product((-1,1),repeat=len(nz)))
    return dict(layouts=len(a),net_A=int(v[0].sum()),net_B=int(v[1].sum()),delta=float(v.mean()),
        wins=int((summed>0).sum()),losses=int((summed<0).sum()),ties=int((summed==0).sum()),
        opposite=int((v[0]*v[1]<0).sum()),p_signflip=tail/2**len(nz))

def checks():
    from balance import load,arms,spec
    assert arms==names and spec==[(k,[99100+100*k+i for i in range(4)]) for k in range(3)]
    load()
    assert paired([1]*4,[1]*4)['p_signflip']==.125
    assert paired([1]*4,[-1]*4)['p_signflip']==1
    assert paired([0]*4,[0]*4)['ties']==4
    assert paired([1,0,-1],[1,1,-1])['delta']==1/6
    assert paired([1,-1],[0,1])['opposite']==1
    print('passed split clustering, sign flips, frozen weight and layout checks')

def audit(partial):
    assert sha(folder/'weights.csv')=='861b436a9a67c7c718ee83f43fbe6e6d7660ff72073d03304f1d2f02b8eb4c67'
    verify.panels['balance']=(99100,names);verify.audit('balance',partial);decode_audit.main('balance')
    rows=read(folder/'episodes.csv');scores={}
    for prev in ('rep','curve','transfer'):
        history=read(Path('horizon')/prev/'episodes.csv')
        for key in ('seed','initial','layout'):assert not {r[key] for r in rows}&{r[key] for r in history}
    for r in rows:
        s=int(r['seed']);scores.setdefault(s,{})[r['arm']]=int(r['ok'])
    assert len(scores)%2==0 and all(list(d)==names for d in scores.values())
    if partial:return
    assert len(scores)==12
    pairs=[];detail=[]
    for other in ('full','scaled','shared','sft','teacher','base'):
        for s,d in scores.items():
            diffs=[d[g+'_balanced']-d['base' if other=='base' else g+'_'+other] for g in ('A','B')]
            detail.append(dict(reference=other,seed=s,task=(s-99100)//100,A=diffs[0],B=diffs[1]))
        for group,ks in [('all',(0,1,2)),('source',(0,1)),('transfer',(2,)),('task0',(0,)),('task1',(1,))]:
            use=[r for r in detail if r['reference']==other and r['task'] in ks]
            row=dict(group=group,reference=other,**paired(*[[r[g] for r in use] for g in ('A','B')]))
            pairs.append(row)
            if group=='all':print(row)
    save(folder/'clustered.csv',pairs);save(folder/'layout_contrasts.csv',detail)

if __name__=='__main__':
    if '--check' in sys.argv:checks()
    else:audit('--partial' in sys.argv)
