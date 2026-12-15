"""Training only uses the first 40 actions of explicit commands in the previous pool."""
from option_common import text, sig, state
from binding_common import contacts
from online2_common import *
root=Path('horizon/ready')
h=40
limit=320
modes=['W','G','H','M']
goals=['A','B']
def train():
    src=root.parent/'option'
    rows=read(src/'episodes.csv')
    assert rows==read(src/'checked.csv') and len(rows)==144
    groups={a:[] for a in ['A0','A1','B0','B1']}
    used=[]
    for r in rows:
        a=r['arm']
        if a not in groups:continue
        path=src/'raw'/(r['seed']+'_'+a+'.npz')
        assert sha(path)==r['sha256'] and r['text']==text(a)
        with np.load(path,allow_pickle=False) as z:
            assert str(z['seed'])==r['seed'] and str(z['arm'])==a
            u=z['actions'][:h,:6].astype(float)
            assert u.shape==(h,6) and np.isfinite(u).all()
            groups[a].append(u)
            used.append(dict(seed=r['seed'],arm=a,sha256=r['sha256']))
    assert all(len(v)==24 for v in groups.values())
    fixed(root/'sources.csv',used)
    weights=[]
    for mode,keys in zip(modes,[[],['A0','A1'],['B0','B1'],['A0','B0']]):
        x=[q for key in keys for q in groups[key]]
        u=np.mean(x,axis=0) if keys else np.zeros((h,6))
        for i,v in enumerate(u):
            weights.append(dict(mode=mode,t=i,**{'u'+str(j):float(a) for j,a in enumerate(v)}))
    fixed(root/'templates.csv',weights)

def load():
    tab=read(root/'templates.csv')
    return {mode:np.array([[float(r['u'+str(j)]) for j in range(6)]+[-1.] for r in tab if r['mode']==mode]) for mode in modes}

def execute(e,seq):
    assert seq.shape==(h,7) and np.isfinite(seq).all()
    trace=[]
    for u in seq:
        ob,*_=e.step(u.tolist())
        trace.append(np.concatenate((contacts(e),state(e))))
    a=np.stack(trace)
    assert a.shape==(h,14) and (a[:,7:].sum(1)<2).all()
    return ob,a

def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
    from reset_branch import ControlEnv,reset
    root.mkdir(exist_ok=True);(root/'raw').mkdir(exist_ok=True)
    train();params=load()
    f=read(root.parent/'option/plan.csv')[0]
    assert sha(Path(f['bddl']))==f['spec']
    old={r['seed'] for p in root.parent.rglob('episodes.csv') if root not in p.parents for r in read(p) if 'seed' in r}
    rows=[]
    e=ControlEnv(bddl_file_name=f['bddl'],has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False,camera_names=['agentview'],camera_widths=256,camera_heights=256,hard_reset=True)
    try:
        for mode in modes:
            for s in range(181100,181124):
                assert str(s) not in old
                reset(e,s);start=sig(e);assert not state(e).any()
                _,a=execute(e,params[mode])
                rows.append(dict(seed=s,bddl=f['bddl'],spec=f['spec'],mode=mode,start=start,branch=sig(e),
                   witness=hashlib.sha256(a.tobytes()).hexdigest(),noise=100*s+81))
    finally:e.close()
    assert len({r['start'] for r in rows})==24
    cases=[dict(**r,goal=g,text=text(g+'0')) for g in goals for r in rows]
    fixed(root/'plan.csv',cases)
    print('verified ready plan',len(cases),sha(root/'plan.csv'))

if __name__=='__main__':main()
