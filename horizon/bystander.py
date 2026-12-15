"""CPU-only paired evidence audit on three historical basket development samples."""
import os,sys
from pathlib import Path
import numpy as np
from verify import read,save,sha
from reset_branch import reset,ControlEnv,get_libero_path
assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
root=Path('horizon/bystander')
texts=['alphabet_soup_and_the_tomato_sauce','alphabet_soup_and_the_cream_cheese_box','cream_cheese_box_and_the_butter']
def fixed(f,rows):
    if not f.exists():save(f,rows)
    assert read(f)==[{k:str(v) for k,v in r.items()} for r in rows]
def plan():
    out=[]
    for k,text in enumerate(texts):
        d=Path(get_libero_path('bddl_files'))/'libero_10'
        b,=d.glob('*_put_both_the_'+text+'_in_the_basket.bddl')
        for j in range(12):
            s=91200+k*100+j;f=Path('teacher/raw')/f'b{s}.npz'
            out.append(dict(task=k,seed=s,path=str(f),raw=sha(f),bddl=str(b),spec=sha(b)))
    fixed(root/'plan.csv',out)
    return read(root/'plan.csv')
def replay(e,r):
    k=int(r['task']);s=int(r['seed']);reset(e,s)
    d=e.env;g=d.parsed_problem['goal_state'];targets=[a[1] for a in g]
    assert len(targets)==2 and all(a[0].lower()=='in' and a[2]=='basket_1_contain_region' for a in g)
    names=sorted(set(d.objects_dict)-set(targets)-{'basket_1'})
    assert len(names)==[5,2,5][k],names
    def xyz(objects):return np.stack([d.sim.data.body_xpos[d.obj_body_id[n]].copy() for n in objects])
    def contact(objects):return np.array([int(d.check_contact(d.robots[0].gripper.contact_geoms,d.objects_dict[n].contact_geoms)) for n in objects])
    with np.load(r['path'],allow_pickle=False) as z:
        assert int(z['task'])==k
        st,gr,u,c,p=[z[a] for a in ['states','grip','actions','contact','post']]
        ok=int(z['success'])
    start=xyz(names);hist=[];hits=[]
    for i,a in enumerate(u):
        assert np.array_equal(st[i],e.get_sim_state()) and np.array_equal(gr[i],e.robots[0].gripper.current_action),(s,i)
        assert np.array_equal(contact(targets),c[i])
        e.step(a.tolist())
        assert np.array_equal(xyz(targets).ravel(),p[i,3:9]) and np.array_equal([int(d._eval_predicate(q)) for q in g],p[i,-2:])
        hits.append(contact(names));hist.append(xyz(names))
    assert ok==int(e.check_success()) and not p[:-1,-2:].all(1).any()
    return dict(names=np.array(names),start=start,xyz=np.stack(hist),hits=np.stack(hits),ok=ok)
def inspect(r,f):
    with np.load(f,allow_pickle=False) as a:
        assert all(str(a[k])==v for k,v in r.items())
        h=a['hits'];p=a['xyz'];names=a['names'];n=len(p);ok=int(a['ok'])
        assert h.shape==(n,len(names)) and p.shape==(n,len(names),3) and np.isfinite(p).all()
        dist=np.linalg.norm(p-a['start'],axis=2)*1000
        assert np.isin(h,[0,1]).all() and 4<=n<=520
        q=[int(n*(i+.5)/4) for i in range(4)]
        v=[]
        for j,name in enumerate(names):
            b=h[:,j];x=dist[:,j]
            v.append(dict(task=r['task'],seed=r['seed'],ok=ok,n=n,item=str(name),contact=int(b.any()),motion=int(x.max()>5),
                          final=int(x[-1]>5),c4=int(b[q].any()),m4=int(x[q].max()>5),peak_mm=x.max(),end_mm=x[-1]))
        return v
def main():
    (root/'raw').mkdir(parents=True,exist_ok=True)
    cases=plan();rows=[];events=[]
    for r in cases:
        f=root/'raw'/(r['seed']+'.npz')
        if not f.exists():
            e=ControlEnv(bddl_file_name=r['bddl'],has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False,
                         camera_names=['agentview'],camera_widths=256,camera_heights=256,hard_reset=True)
            try:data=replay(e,r)
            finally:e.close()
            t=f.with_suffix('.part.npz');assert not t.exists()
            np.savez(t,**r,**data);t.replace(f)
        v=inspect(r,f);events.extend(v)
        rows.append(dict(task=r['task'],seed=r['seed'],ok=v[0]['ok'],n=v[0]['n'],sha256=sha(f)))
        save(root/'episodes.csv',rows)
        if len(rows)%6==0:print('committed',len(rows),flush=True)
    assert len(rows)==36 and len(events)==144 and sum(r['ok'] for r in rows)==28
    fixed(root/'events.csv',events)
    print('verified 36 replays',sum(r['n'] for r in rows),sha(root/'events.csv'))
if __name__=='__main__':main()
