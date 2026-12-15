"""Decompose historical On interruptions. No rendering, no O/P/Q data."""
import sys,os,itertools
from pathlib import Path
import numpy as np
from contact_history import reset,fresh,contact,coords,predicates
from witness import out,root,sha,read,save,freeze

def plan():
    assert sha(out/'duration.csv')=='eaeb8945eb57b643e6f5a1ef9a2c9731a34cd9036685878c2ffaf0d929ad25eb'
    rows=[r for r in read(out/'duration.csv') if r['k']=='8']
    bad=[r for r in rows if int(r['longest_gap'])>=4]
    assert len(rows)==326 and len(bad)==14
    # One control per affected layout if an uninterrupted trial exists.
    extra=[]
    for seed in sorted({r['seed'] for r in bad}):
        ok=[r for r in rows if r['seed']==seed and r['longest_gap']=='0']
        if ok:extra.append(min(ok,key=lambda r:(r['pool'],r['arm'])))
    return sorted(bad+extra,key=lambda r:(r['task'],r['seed'],r['arm']))

def audit(e,r):
    s,k,t,h=map(int,[r[x] for x in ('seed','task','met','first_touch')])
    f=root/r['pool']/'test'/(str(s)+'_'+r['arm']+'.npz')
    assert sha(f)==r['sha256']
    with np.load(f,allow_pickle=False) as z:
        states,actions,pre,touch=[z[v] for v in ['states','actions','pre','contact']]
    reset(e,s)
    d=e.env;g=d.parsed_problem['goal_state'][0]
    assert [g[0].lower(),g[1],g[2]]==['on','porcelain_mug_1','plate_1']
    cup,plate=[d.object_states_dict[name] for name in g[1:]]
    assert not touch[:h,1].any() and touch[h,1]
    data=[]
    for i in range(h+1):
        np.testing.assert_array_equal(e.get_sim_state(),states[i])
        if i>=t:
            np.testing.assert_array_equal(contact(e),touch[i])
            np.testing.assert_array_equal(predicates(e,k),pre[i,-2:])
            np.testing.assert_array_equal(coords(e).reshape(-1),pre[i,3:9])
            x,y=[d.sim.data.body_xpos[d.obj_body_id[n]].copy() for n in g[1:]]
            dist=np.linalg.norm(x[:2]-y[:2]);c=bool(plate.check_contact(cup))
            above=x[2]>=y[2]
            assert bool(pre[i,-2])==bool(c and above and dist<.03)
            data.append((i,dist,c,above,x,y))
        if i<h:e.step(actions[i].tolist())
    off=pre[t:h+1,-2]==0
    runs=[list(grp) for bit,grp in itertools.groupby(range(len(off)),key=lambda i:bool(off[i])) if bit]
    gap=max(runs,key=len,default=[])
    assert len(gap)==int(r['longest_gap'])
    a=gap[0]-1 if gap else 0
    assert a>=0
    z=gap or list(range(len(off)))
    def displacement(j):return 1000*max(np.linalg.norm(data[i][j]-data[a][j]) for i in z)
    return dict(seed=s,task=k,pool=r['pool'],arm=r['arm'],steps=h+1,met=t,contactB=h,length=len(gap),
                begin=t+a+1 if gap else -1,n_off=int(off.sum()),
                separated=sum(int(not data[i][2]) for i in gap),outside=sum(int(data[i][1]>=.03) for i in gap),
                below=sum(int(not data[i][3]) for i in gap),gripper=sum(int(touch[t+i,0]) for i in gap),
                offset_mm=1000*max(data[i][1] for i in z),cup_mm=displacement(4),plate_mm=displacement(5),
                raw=r['sha256'])

if __name__=='__main__':
    assert sys.argv[1:]==['--run'] and os.environ['CUDA_VISIBLE_DEVICES']=='-1'
    base=Path('/opt/vla-runtime/env/lib/python3.12/site-packages/libero/libero/envs')
    assert sha(base/'object_states/base_object_states.py')=='ca6f53123336b6487bdb4feb02534ddb3a0627a4b847fe89da4460520ef01366'
    assert sha(base/'predicates/base_predicates.py')=='319137e95330dbb22a266a8dceb8110f18413c2bf17461550222228c4bc310a1'
    todo=plan();freeze('physical_plan.csv',todo);dest=out/'physical.csv'
    done=read(dest) if dest.exists() else []
    assert [r['raw'] for r in done]==[r['sha256'] for r in todo[:len(done)]]
    for k in (2,3):
        group=[r for r in todo[len(done):] if int(r['task'])==k]
        if not group:continue
        e=fresh(k)
        try:
            for r in group:
                assert todo[len(done)]==r
                q=audit(e,r);done.append(q);save(dest,done)
                print(len(done),q['seed'],q['arm'],q['length'],flush=True)
        finally:e.close()
    assert len(done)==len(todo)==24
    print('verified physical',len(done),sum(int(r['steps']) for r in done),sha(dest))
