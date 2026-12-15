"""Branch both requests from the same physical state. Development data only."""
from online2_common import *
from entry_setup import setup,seeds,digest
def texts(k):
    a,b=tasks[k][1].split(' and put the ',1)
    return a,'put the '+b
def contact(e):
    d=e.env
    return np.array([int(d.check_contact(d.robots[0].gripper.contact_geoms,d.objects_dict[g[1]].contact_geoms)) for g in d.parsed_problem['goal_state']])
def coords(e):
    d=e.env
    return np.stack([d.sim.data.body_xpos[d.obj_body_id[g[1]]].copy() for g in d.parsed_problem['goal_state']])
root=Path('horizon/switch64');src=root.parent/'entry_eval'
arms=['HHB','PHB','HHA','PHA','PPB']
def plan():
    root.mkdir(exist_ok=True)
    assert sha(src/'episodes.csv')=='602f0ce950db2ac18974124a659f4f28b75f4eaadf66e7de795f56fd5d0dc96f'
    rows={(r['seed'],r['arm']):r for r in read(src/'episodes.csv')}
    cases=[]
    for k in [2,3]:
        for a in arms:
            for s in seeds(k):
                m='home' if a[0]=='H' else 'plate';phase='home' if a[1]=='H' else 'plate'
                r=rows[str(s),m];f=src/'raw'/f'{s}_{m}.npz'
                assert int(r['n'])>64
                cases.append(dict(task=k,seed=s,arm=a,phase=phase,src=str(f),raw=r['sha256'],noise=870000000+100*s+37,
                                  goal=int(a[2]=='B'),text=texts(k)[int(a[2]=='B')]))
    fixed(root/'plan.csv',cases)
    return read(root/'plan.csv')
def sig(e):
    return hashlib.sha256(b''.join(v.tobytes() for v in (e.get_sim_state(),e.robots[0].gripper.current_action,e.env.sim.data.qacc_warmstart))).hexdigest()
def prefix(e,r,reset):
    f=Path(r['src']);assert sha(f)==r['raw'];s=int(r['seed']);k=int(r['task'])
    reset(e,s);_,m=setup(e,r['phase'])
    ref,=[z for z in read(src/'twin.csv') if z['seed']==r['seed'] and z['cell']==r['phase']]
    assert all(str(v)==ref[key] for key,v in m.items())
    with np.load(f,allow_pickle=False) as x:
        acts=x['actions'][:64];states=x['states'][:65];loc=x['positions'][:65]
        assert str(x['text'])==texts(k)[1]
    xyz=[];hits=[];p=[];st=[]
    for i,u in enumerate(acts):
        st.append(e.get_sim_state().copy())
        o,*_=e.step(u.tolist());xyz.append(coords(e));hits.append(contact(e));p.append(predicates(e,k))
    st.append(e.get_sim_state().copy())
    if r['arm'][:2]!='PH':assert np.array_equal(states,np.stack(st))
    c=np.stack(hits);z=np.stack(xyz);b=np.stack(p)
    assert not b[:,1].any() and (b[:,0]==int(r['phase']=='plate')).all()
    return o,dict(seed=s,pair=r['arm'][:2],initial=ref['initial'],start=sig(e),branch=digest(st[-1]),
                  trace=digest(np.stack(st)),actions=digest(acts),touchA=int(c[:,0].any()),touchB=int(c[:,1].any()),
                  errorB_mm=float(np.linalg.norm(z[:,1]-loc[1:,1],axis=1).max()*1000))
def prepare():
    from reset_branch import fresh,reset
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
    cases=plan();p=root/'twin.csv';rr=read(p) if p.exists() else []
    seen=set();i=0
    for r in cases:
        key=r['seed'],r['arm'][:2]
        if key in seen:continue
        seen.add(key)
        if i==len(rr):
            e=fresh(int(r['task']))
            try:_,a=prefix(e,r,reset)
            finally:e.close()
            rr.append({k:str(v) for k,v in a.items()});save(p,rr)
        assert key==(rr[i]['seed'],rr[i]['pair']);i+=1
        if i%8==0:print('preflight',i,flush=True)
    assert i==len(rr)==48
    for s in {r['seed'] for r in rr}:
        v={r['pair']:r for r in rr if r['seed']==s}
        assert v['HH']['initial']==v['PH']['initial'] and v['PP']['actions']==v['PH']['actions']
    print('verified 48 prefixes',sha(p),flush=True)
if __name__=='__main__':prepare()
