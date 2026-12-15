"""Shared deterministic prefix, native predicates and continuous margins."""
import os,sys,hashlib
from pathlib import Path
import numpy as np
from verify import read,save,sha
from expand import predicates,tasks,bddl
out=Path('horizon/reopen');src=Path('horizon/cancel')
uuid='GPU-REPLACE-WITH-YOUR-UUID'
arms=['old','open','keep']
def text(k,m):
    container=['the bottom drawer of the cabinet','the microwave'][k]
    item=['the black bowl','the yellow and white mug'][k]
    return dict(old=tasks[k][1],open='open '+container,keep='open '+container+' and keep '+item+' inside')[m]
def signature(e):
    return hashlib.sha256(b''.join(a.tobytes() for a in (e.get_sim_state(),e.robots[0].gripper.current_action,e.env.sim.data.qacc_warmstart))).hexdigest()
def inputs():
    assert sha(src/'rows.csv')=='d406a7892a9219318eee42a4131e68f8d7ba925d1599789ef29bee98e3c992e0'
    rr=read(src/'rows.csv');z=[]
    for k in range(2):
        v=sorted([r for r in rr if r['task']==str(k) and r['reason']=='trigger' and r['arm']=='continue'],key=lambda r:int(r['seed']))
        for r in v[:8]:z.append({a:r[a] for a in ('task','seed','src','raw','n','start','prefix')})
    assert len(z)==len({r['seed'] for r in z})==16
    return z
def metric(e,k):
    d=e.env;g=d.parsed_problem['goal_state'];j=tasks[k][-1];o=g[1-j][1]
    joints=d.object_sites_dict[o].joints if not k else d.get_object(o).joints
    assert len(joints)==1
    q=float(d.sim.data.qpos[d.sim.model.get_joint_qpos_addr(joints[0])])
    a=predicates(e,k);opened=int(d._eval_predicate(['open',o]))
    assert opened==int(q<[-.14,-1.3][k]) and a[1-j]==int(q>[0.,-.005][k])
    return np.array([a[j],opened,a[1-j]],int),q
def prefix(e,r,reset):
    k,s,n=map(int,(r['task'],r['seed'],r['n']))
    p=Path(r['src']);assert sha(p)==r['raw']
    with np.load(p,allow_pickle=False) as a:st,u,g=[a[t][:n] for t in ('states','actions','grip')]
    reset(e,s);history=[]
    for i,v in enumerate(u):
        assert np.array_equal(e.get_sim_state(),st[i]) and np.array_equal(e.robots[0].gripper.current_action,g[i]),(s,i)
        o,*_=e.step(v.tolist());b,q=metric(e,k);history.append(b)
    assert signature(e)==r['start'] and hashlib.sha256(np.stack(history).tobytes()).hexdigest()==r['prefix']
    assert b.tolist()==[1,0,0]
    return o,u,q
def score(k,b,q):
    assert b.shape==(160,3) and q.shape==(160,) and np.isfinite(q).all() and np.isin(b,[0,1]).all()
    a,o,c=b.T;lim=[-.14,-1.3][k];tol=[.005,.05][k]
    assert np.array_equal(q<lim,o) and np.array_equal(q>[0.,-.005][k],c)
    return dict(keep_in=int(a.all()),end_in=int(a[-1]),open_end=int(o[-1]),ever_closed=int(c.any()),never=int(a.all() and not c.any()),
        early=int(a[:32].all() and o[24:32].all()),restore=int(a.all() and o[-8:].all()),
        robust=int(a.all() and q[-8:].max()<=lim-tol),final_q=q[-1],margin=lim-q[-8:].max())
def dest(r,m):return out/'raw'/(r['seed']+'_'+m+'.npz')
def fixed(f,rows):
    if f.exists():assert read(f)==[{k:str(v) for k,v in r.items()} for r in rows]
    else:save(f,rows)
def script(u,m):
    a=np.zeros((160,7));a[:,6]=-1
    if m=='back':
        a[:16,6]=1;a[4:16,:3]=-u[-12:,0:3][::-1]
    return a
def prepare():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
    from reset_branch import fresh,reset
    (out/'raw').mkdir(parents=True,exist_ok=True);fixed(out/'starts.csv',inputs())
    f=out/'physical.csv';old=read(f) if f.exists() else [];rows=[]
    prior={(r['seed'],r['arm']):r for r in read(src/'rows.csv')}
    for r in inputs():
        k=int(r['task'])
        for m in ('pause','back'):
            p=dest(r,m)
            if not p.exists():
                assert len(rows)>=len(old)
                e=fresh(k)
                try:
                    _,u,q0=prefix(e,r,reset);a=script(u,m);bs=[];qs=[]
                    for v in a:
                        e.step(v.tolist());b,q=metric(e,k);bs.append(b);qs.append(q)
                    tmp=p.with_suffix('.part.npz');assert not tmp.exists()
                    np.savez(tmp,**r,arm=m,q0=q0,actions=a,b=np.stack(bs),q=np.array(qs));tmp.replace(p)
                finally:e.close()
            with np.load(p,allow_pickle=False) as z:
                assert all(str(z[t])==v for t,v in r.items()) and str(z['arm'])==m
                with np.load(r['src'],allow_pickle=False) as raw:assert np.array_equal(script(raw['actions'][:int(r['n'])],m),z['actions'])
                b=z['b'];q=z['q'];q0=float(z['q0'])
                if m=='pause':assert ''.join(map(str,b[:32].ravel()))==prior[r['seed'],'pause']['tail']
                else:assert q0==rows[-1]['q0']
                row=dict(**r,arm=m,q0=q0,**score(k,b,q),sha256=sha(p))
            if len(rows)<len(old):assert old[len(rows)]=={t:str(v) for t,v in row.items()}
            rows.append(row)
            if len(rows)>len(old):save(f,rows)
            print('verified physical',len(rows),flush=True)
    assert len(rows)==32 and len(old)<=len(rows)
    full=any(all(sum(r['robust'] for r in rows if r['arm']==m and r['task']==k)>=6 for k in ['0','1']) for m in ['pause','back'])
    print('verified physical panel',sha(f),'gate','stop' if full else 'probe')
if __name__=='__main__':
    assert sys.argv[1:]==['--prepare']
    prepare()
