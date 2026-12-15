"""Evaluate allowed pairings after one item is already committed."""
from online2_common import *
root=Path('horizon/binding')
objects=['alphabet_soup_1','cream_cheese_1','tomato_sauce_1','butter_1','ketchup_1','milk_1','orange_juice_1']
words=['alphabet soup','cream cheese box','tomato sauce','butter']
modes=['choice','pair','direct'];limit=224
def goal(a,x):return 2+(a^x)
def request(a,x,m):
    if m=='direct':return 'put the '+words[goal(a,x)]+' in the basket'
    def pair(j):return 'the '+words[j]+' and the '+words[goal(j,x)]
    if m=='pair':return 'put both '+pair(a)+' in the basket'
    assert m=='choice'
    return 'keep the item in the basket and add one item to complete either '+pair(0)+' or '+pair(1)
def sig(e):
    return hashlib.sha256(b''.join(v.tobytes() for v in (e.get_sim_state(),e.robots[0].gripper.current_action,e.env.sim.data.qacc_warmstart))).hexdigest()
def state(e):
    d=e.env
    return np.array([int(d._eval_predicate(['in',n,'basket_1_contain_region'])) for n in objects],dtype=np.int8)
def contacts(e):
    d=e.env;return np.array([int(d.check_contact(d.robots[0].gripper.contact_geoms,d.objects_dict[n].contact_geoms)) for n in objects],dtype=np.int8)
def prefix(e,r,reset):
    s=int(r['seed']);a=int(r['a']);f=Path(r['path'])
    assert sha(f)==r['raw'] and sha(Path(r['bddl']))==r['spec']
    assert [x[1] for x in e.env.parsed_problem['goal_state']]==[objects[a],objects[goal(a,0)]]
    with np.load(f,allow_pickle=False) as z:
        st,g,u,p,im=[z[k] for k in ('states','grip','actions','post','imagesha')]
    reset(e,s);assert not state(e).any()
    count=free=0
    for i,v in enumerate(u[:min(len(u)-1,520-limit)]):
        assert np.array_equal(st[i],e.get_sim_state()) and np.array_equal(g[i],e.robots[0].gripper.current_action)
        o,*_=e.step(v.tolist());b=state(e)
        assert np.array_equal(b[[a,goal(a,0)]],p[i,-2:])
        if b.sum()>b[a]:return None,dict(t=i+1,why='extra',start='',image='')
        count=count+1 if b[a] else 0
        free=free+1 if b[a] and not contacts(e)[a] else 0
        if count>=8 and free>=4:
            assert np.array_equal(st[i+1],e.get_sim_state()) and np.array_equal(g[i+1],e.robots[0].gripper.current_action)
            return o,dict(t=i+1,why='ready',start=sig(e),image=str(im[i+1]))
    return None,dict(t=min(len(u)-1,520-limit),why='no_trigger',start='',image='')
def prepare():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
    from reset_branch import ControlEnv,reset
    root.mkdir(exist_ok=True);(root/'raw').mkdir(exist_ok=True)
    inputs=[dict(**q,a=str(int(q['task'])//2)) for q in read(root.parent/'bystander/plan.csv') if q['task'] in ('0','2')]
    assert len(inputs)==24
    table=root/'candidates.csv';rows=read(table) if table.exists() else []
    for i,r in enumerate(inputs):
        if i<len(rows):
            assert all(rows[i][k]==v for k,v in r.items());continue
        e=ControlEnv(bddl_file_name=r['bddl'],has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False,camera_names=['agentview'],camera_widths=256,camera_heights=256,hard_reset=True)
        try:_,info=prefix(e,r,reset)
        finally:e.close()
        rows.append({k:str(v) for k,v in dict(**r,**info).items()});save(table,rows)
        if len(rows)%4==0:print('preflight',len(rows),flush=True)
    valid=[sorted([r for r in rows if r['a']==str(a) and r['why']=='ready'],key=lambda r:r['seed']) for a in (0,1)]
    n=min(8,*map(len,valid))
    print('available',list(map(len,valid)),n,flush=True)
    if n<6:print('insufficient starts');return
    cases=[]
    for a in (0,1):
        assert sorted(request(a,0,'choice').split())==sorted(request(a,1,'choice').split())
        assert '(:language '+request(a,0,'pair')+')' in Path(valid[a][0]['bddl']).read_text()
        for m in modes:
            for x in (0,1):
                for r in valid[a][:n]:
                    cases.append(dict(**r,mode=m,x=x,target=goal(a,x),text=request(a,x,m),noise=760000000+int(r['seed'])*100+67))
    fixed(root/'plan.csv',cases)
    print('verified binding plan',len(cases),sha(root/'plan.csv'),flush=True)
if __name__=='__main__':prepare()
