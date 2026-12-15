"""Paired legal alternatives in an empty basket, one common simulator definition."""
from binding_common import state,objects,sig,request
from online2_common import *
root=Path('horizon/option')
arms=['A0','B0','A1','B1','AB','BA']
def text(arm):
    def pair(k):return request(int(k=='B'),0,'pair')
    if arm[1] in '01':return pair(arm[0])
    one,two=[pair(k)[len('put both '):-len(' in the basket')] for k in arm]
    assert one.startswith('the ') and two.startswith('the ')
    return 'put either '+one+' or '+two+' in the basket'
def coords(e):
    d=e.env
    return np.stack([d.sim.data.body_xpos[d.obj_body_id[n]][:2].copy() for n in objects[:4]]).ravel()
def preflight():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
    from reset_branch import reset,ControlEnv
    root.mkdir(exist_ok=True);(root/'raw').mkdir(exist_ok=True)
    rows=read(root.parent/'bystander/plan.csv')
    for k,arm in [('0','A0'),('2','B0')]:
        h=next(v for v in rows if v['task']==k)
        f=Path(h['bddl']);assert sha(f)==h['spec'] and '(:language '+text(arm)+')' in f.read_text()
        if k=='0':env=h
    old={r['seed'] for p in root.parent.rglob('episodes.csv') if root not in p.parents for r in read(p) if 'seed' in r}
    out=[];layout=[]
    for s in range(161100,161124):
        assert str(s) not in old
        e=ControlEnv(bddl_file_name=env['bddl'],has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False,camera_names=['agentview'],camera_widths=256,camera_heights=256,hard_reset=True)
        try:
            reset(e,s);assert not state(e).any()
            xy=coords(e);assert np.isfinite(xy).all() and len(xy)==8
            layout.append(dict(seed=s,bddl=env['bddl'],spec=env['spec'],start=sig(e),**{'f'+str(j):float(x) for j,x in enumerate(xy)}))
        finally:e.close()
    assert len({q['start'] for q in layout})==24
    for arm in arms:
        for q in layout:
            out.append(dict(**q,arm=arm,text=text(arm),noise=100*q['seed']+71+int(arm[-1]=='1')))
    fixed(root/'plan.csv',out)
    print('verified option plan',len(out),sha(root/'plan.csv'))
if __name__=='__main__':preflight()
