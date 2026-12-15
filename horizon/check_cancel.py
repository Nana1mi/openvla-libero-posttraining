"""Recompute the prefix trigger and check all V branch labels. Works on host or Research host."""
from pathlib import Path
import hashlib,csv,sys
d=Path('outputs/horizon') if Path('outputs/horizon/cancel/plan.csv').exists() else Path('horizon')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(f):return list(csv.DictReader((d/f).open(encoding='utf8')))
def check(n=None):
    for line in (d/'cancel_inputs.sha256').read_text().splitlines():
        h,f=line.split('  ')
        assert sha(d/f[8:])==h
    remote=d==Path('horizon')
    plan=read('cancel/plan.csv');rows=read('cancel/rows.csv' if n is None else f'cancel/rows_{n}.csv')
    if n is not None:assert len(rows)==n
    assert len(plan)==len({r['seed'] for r in plan})==40
    seen=set()
    for p in plan:
        reps=[a for a in read(p['pool']+'/episodes.csv') if a['seed']==p['seed']]
        assert len(reps)==4 and len({r['initial'] for r in reps})==1
        valid=[r for r in reps if int(r['first'])>0];a=min(valid or reps,key=lambda r:int(r['rep']))
        assert p['eligible']==str(int(bool(valid))) and a['sha256']==p['raw'] and a['file']==p['src'] and p['task']==a['task']
    i=0;count={};diag=[]
    for p in plan:
        if not int(p['eligible']):continue
        if i==len(rows) and n is not None:break
        first=rows[i];eligible=first['reason']=='trigger';count[first['reason']]=count.get(first['reason'],0)+1
        complete=True
        for arm in (['continue','pause','lift'] if eligible else ['continue']):
            if i==len(rows) and n is not None:complete=False;break
            r=rows[i];i+=1
            assert r['arm']==arm and all(r[k]==p[k] for k in p)
            assert all(r[k]==first[k] for k in ('n','start','reason','prefix'))
            assert int(r['cost'])==int(r['n'])+32*int(eligible)
            f=d/'cancel'/(r['seed']+'_'+arm+'.npz')
            if remote:
                import numpy as np
                assert sha(f)==r['sha256']
                with np.load(f,allow_pickle=False) as a:
                    seq=a['seq'];tail=a['tail']
                    assert len(seq)==int(r['n']) and hashlib.sha256(seq.tobytes()).hexdigest()==r['prefix']
                    assert str(a['start'])==r['start'] and str(a['raw'])==r['raw']
                    assert ''.join(str(int(b)) for b in tail.flatten())==r['tail']
                    assert np.isin(seq,[0,1]).all() and (seq[:,1:].sum(1)<=1).all()
                    flags=[tuple(row)==(1,1,0) for row in seq]
                    ready=next((j for j in range(7,len(flags)) if all(flags[j-7:j+1])),None)
                    if ready is None:reason='no_stable_open'
                    else:
                        stop=next((j for j in range(ready+1,len(seq)) if not flags[j]),None)
                        if stop is None:reason='stayed_open'
                        else:
                            assert stop==len(seq)-1
                            reason='lost' if not seq[stop,0] else 'jump' if seq[stop,2] else 'trigger'
                    assert reason==r['reason']
            if eligible:
                t=r['tail'];assert len(t)==96 and set(t)<={'0','1'}
                kept='0' not in t[::3];closed='1' in t[2::3]
                restore=kept and t[1::3][-8:]=='11111111'
                assert all(int(r[k])==int(x) for k,x in dict(kept=kept,closed=closed,never=kept and not closed,restore=restore,both=restore and not closed,end_in=t[-3]).items())
            else:assert r['tail']==''
        if eligible and complete:diag.append(rows[i-2])
    assert i==len(rows)
    if n is None:
        assert len({r['seed'] for r in rows})==sum(int(p['eligible']) for p in plan)
        if remote:assert len(list((d/'cancel').glob('*.npz')))==len(rows)
        by=[sum(r['task']==k for r in diag) for k in '01']
        gap=[sum(r['task']==k and r['never']=='1' and r['restore']=='0' for r in diag) for k in '01']
        print(count,by,gap,'screen',len(diag)>=12 and min(by)>=4 and sum(gap)>=4 and min(gap)>=1)
    print('verified cancel rows',i,'complete triples',len(diag),'actions',sum(int(r['cost']) for r in rows),'reset',10*i)
if __name__=='__main__':check(*map(int,sys.argv[1:]))
