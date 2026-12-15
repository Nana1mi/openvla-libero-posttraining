"""Counterfactual cancellation after an online detectable partial closure. CPU only."""
import os,sys,hashlib
from pathlib import Path
import numpy as np
from verify import read,save,sha
from reset_branch import fresh,reset
from expand import tasks,predicates
assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
d=Path('horizon/cancel');d.mkdir(exist_ok=True)
def plan():
    out=[]
    for pool in ['expand','breadth','retest_pool']:
        rows=read(Path('horizon')/pool/'episodes.csv')
        for s in sorted({r['seed'] for r in rows if r['task'] in ('0','1')}):
            reps=sorted([r for r in rows if r['seed']==s],key=lambda r:int(r['rep']))
            assert len(reps)==4 and len({r['initial'] for r in reps})==1
            cand=[r for r in reps if int(r['first'])>0];rep=cand[0] if cand else reps[0]
            out.append(dict(pool=pool,seed=s,task=rep['task'],rep=rep['rep'],src=rep['file'],raw=rep['sha256'],eligible=int(bool(cand))))
    assert len(out)==40 and len({r['seed'] for r in out})==40
    return sorted(out,key=lambda r:(r['seed'][-2:],r['pool'],r['task']))
def bits(e,k):
    goals=e.env.parsed_problem['goal_state'];j=tasks[k][-1];obj=goals[1-j][1]
    assert obj==['white_cabinet_1_bottom_region','microwave_1'][k]
    a=predicates(e,k);o=int(e.env._eval_predicate(['open',obj]))
    assert o+a[1-j]<=1
    return np.array([a[j],o,a[1-j]],int)
def signature(e):
    return hashlib.sha256(b''.join(a.tobytes() for a in (e.get_sim_state(),e.robots[0].gripper.current_action,e.env.sim.data.qacc_warmstart))).hexdigest()
def branch(e,r,arm):
    k=int(r['task']);j=tasks[k][-1];f=Path(r['src']);assert sha(f)==r['raw']
    with np.load(f,allow_pickle=False) as a:
        st,g,u,p=[a[key] for key in ('states','grip','actions','post')]
    assert p[:,j].any()
    reset(e,int(r['seed']));seq=[];run=0;ready=False;reason='no_stable_open'
    def step(i):
        assert np.array_equal(st[i],e.get_sim_state()) and np.array_equal(g[i],e.robots[0].gripper.current_action),(r['seed'],arm,i,float(np.max(abs(st[i]-e.get_sim_state()))),g[i],e.robots[0].gripper.current_action)
        e.step(u[i].tolist());v=bits(e,k)
        assert v[0]==p[i,j] and v[2]==p[i,1-j]
        return v
    for i in range(len(u)):
        v=step(i);seq.append(v);inside,opened,closed=v
        if ready:
            if not inside:reason='lost';break
            if closed:reason='jump';break
            if not opened:reason='trigger';break
        run=run+1 if inside and opened else 0
        if run>=8:ready=True;reason='stayed_open'
    n=len(seq);start=signature(e);tail=[]
    if reason=='trigger':
        for t in range(32):
            if arm=='continue' and n+t<len(u):v=step(n+t)
            else:
                e.step([0,0,.2 if arm=='lift' and 8<=t<20 else 0.,0,0,0,-1])
                v=bits(e,k)
            tail.append(v)
    return dict(**r,arm=arm,reason=reason,n=n,start=start,seq=np.stack(seq),tail=np.array(tail,dtype=int).reshape(-1,3),recorded=min(32,len(u)-n) if arm=='continue' and tail else 0)
def inspect(f,r,arm):
    with np.load(f,allow_pickle=False) as a:
        assert all(str(a[k])==str(v) for k,v in r.items()) and str(a['arm'])==arm
        b=a['tail'];prefix=a['seq'];reason=str(a['reason']);n=int(a['n'])
        assert prefix.shape==(n,3) and len(b)==32*int(reason=='trigger') and np.isin(b,[0,1]).all()
        row=dict(**r,arm=arm,reason=reason,n=n,start=str(a['start']),prefix=hashlib.sha256(prefix.tobytes()).hexdigest(),
            recorded=int(a['recorded']),cost=n+len(b),kept='',never='',restore='',both='',closed='',end_in='',tail='',sha256=sha(f))
        if len(b):
            assert list(prefix[-1])==[1,0,0] and (b[:,1:].sum(1)<=1).all()
            kept=int(b[:,0].all());never=int(kept and not b[:,2].any());restore=int(kept and b[-8:,1].all())
            row.update(kept=kept,never=never,restore=restore,both=never*restore,closed=int(b[:,2].any()),end_in=int(b[-1,0]),tail=''.join(map(str,b.ravel())))
        return row
def main():
    todo=plan();p=d/'plan.csv'
    if p.exists():assert read(p)==[{k:str(v) for k,v in r.items()} for r in todo]
    else:save(p,todo)
    tab=d/'rows.csv';old=read(tab) if tab.exists() else [];rows=[];es={}
    try:
        for r in todo:
            if not r['eligible']:continue
            k=int(r['task']);prev=None
            for arm in ('continue','pause','lift'):
                f=d/(r['seed']+'_'+arm+'.npz')
                if not f.exists():
                    assert len(rows)>=len(old)
                    if k in es:es.pop(k).close()
                    es[k]=fresh(k)
                    tmp=f.with_suffix('.part.npz');assert not tmp.exists()
                    np.savez(tmp,**branch(es[k],r,arm));tmp.replace(f)
                v=inspect(f,r,arm)
                if prev:assert all(v[k]==prev[k] for k in ['prefix','n','start','reason'])
                if len(rows)<len(old):assert old[len(rows)]=={k:str(x) for k,x in v.items()}
                rows.append(v);prev=v
                if len(rows)>len(old):save(tab,rows)
                print('verified',len(rows),r['seed'],arm,flush=True)
                if v['reason']!='trigger':break
    finally:
        for e in es.values():e.close()
    assert len(rows)>=len(old)
    print('done cancel',len(rows),sha(tab))
if __name__=='__main__':
    assert sys.argv[1:]==['--run']
    main()
