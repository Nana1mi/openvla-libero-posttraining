"""One locked demonstration, no test feedback in any policy update."""
from pathlib import Path
import numpy as np, hashlib, os, csv, json, sys, ast
from original_pool import fixed, read, save, sha, uuid, cap
from binding_common import state, sig
from original_teacher import history, mode
def group(y):
    y=np.array(y,dtype=float);assert len(y)==2 and np.isin(y,[0,1]).all()
    adv=(y-y.mean())/(y.std(ddof=1)+1.e-6)
    out=[]
    for j,c in enumerate(y):
        sib=next((i for i,v in enumerate(y) if v and i!=j),-1)
        out.append((float(adv[j]),sib,int(c==0 and sib>=0)))
    return out

from draw_check import commands
from online2_common import fp32
root=Path('horizon/duo')
demo=Path('demo0.npz')
demo_hash='3c0151c092012f5c835a3e0a03aa3f489eed96a49972d502e2508faf4fdefca7'
task='put both the alphabet soup and the tomato sauce in the basket'
parts=['put the alphabet soup in the basket','put the tomato sauce in the basket']
names='CDEFG'
init=dict(C='A',D='A',E='B',F='B',G='S')
def poolname(a,r):return f'p{r}'+(init[a] if r==1 else a)
def source(a,r):return init[a] if r==1 else a+'1'
def checkpoint(label):return root/label/'weights.pt'
def goals(e):return state(e)[[0,2]]
def quant(a):
    st=json.loads(Path('native/model/config.json').read_text())['norm_stats']['libero_10']['action']
    assert st['mask']==[True]*6+[False]
    l,h=[np.array(st[k])[:6] for k in ['q01','q99']]
    v=np.zeros_like(a,dtype=float)
    v[:,:6]=np.clip(2*(a[:,:6]-l)/(h-l)-1,-1,1)
    v[:,6]=1-np.clip(a[:,6],0,1)
    ids=32000-np.digitize(v,np.linspace(-1,1,256))
    assert np.array_equal(ids[:,6],np.where(a[:,6]<0,31744,31872))
    return ids
def plans():
    train=[dict(stage='pool',round=r,seed=s,rep=j,noise=100*s+j) for r in [1,2] for s in range(201000+r*100,201016+r*100) for j in range(2)]
    test=[dict(stage='eval',round=0,seed=s,rep=0,noise=100*s+91) for s in range(192100,192124)]
    return train+test
def prepare():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
    root.mkdir(exist_ok=True)
    assert sha(demo)==demo_hash
    with np.load(demo,allow_pickle=False) as z:
        assert z['agentview_rgb'].shape==(388,128,128,3) and z['actions'].shape==(388,7)
        assert np.array_equal(z['states'][1:,1:8],z['joint_states'][:-1])
        assert np.isfinite(z['states']).all() and np.isfinite(z['actions']).all()
        assert np.flatnonzero(z['rewards']).tolist()==[387] and z['rewards'][-1]>0
        ids=quant(z['actions'][1:])
        assert ids.min()>=31744 and ids.max()<32000
        fixed(root/'demo.csv',[dict(source='LIBERO/libero_10/LIVING_ROOM_SCENE2/data/demo_0',sha256=demo_hash,steps=388,aligned=387,terminal=1,task=task,
            images=hashlib.sha256(z['agentview_rgb'][:-1].tobytes()).hexdigest(),sft_labels=hashlib.sha256(ids.astype('<i8').tobytes()).hexdigest())])
    import ast
    fetch=Path('native/fetch.py').read_text()
    assert '80970322773f81baa2e22fe495d0487b93a05cfa' in fetch
    shards=ast.literal_eval(next(x for x in fetch.splitlines() if x.startswith('parts='))[6:])
    files=[]
    for i,(size,expected) in enumerate(shards,1):
        p=Path('native/model')/f'model-{i:05}-of-00004.safetensors'
        with p.open('rb') as f:v=hashlib.file_digest(f,'sha256').hexdigest()
        assert v==expected and p.stat().st_size==size
        files.append(dict(path=str(p),size=size,sha256=v))
    assert len(files)==4
    fixed(root/'model.csv',files)
    from reset_branch import reset,ControlEnv
    from libero.libero import get_libero_path
    p=Path(get_libero_path('bddl_files'))/'libero_10'/('LIVING_ROOM_SCENE2_'+task.replace(' ','_')+'.bddl')
    assert '(:language '+task+')' in p.read_text()
    allrows=plans();seeds=sorted({r['seed'] for r in allrows})
    old=set()
    for pat in ('episodes.csv','plan.csv'):
        for f in root.parent.rglob(pat):
            if root not in f.parents:
                old.update(q['seed'] for q in read(f) if 'seed' in q)
    assert len(seeds)==56 and not old.intersection(str(x) for x in seeds if x>=201100)
    prior=root.parent/'oneshot'
    assert sha(prior/'demo.csv')==sha(root/'demo.csv') and sha(prior/'model.csv')==sha(root/'model.csv')
    from shutil import copyfile
    for a in 'ABS':
        for folder in (a,'eval_'+a):
            for src in (prior/folder).rglob('*'):
                if src.suffix not in ('.csv','.pt'):continue
                dst=root/src.relative_to(prior)
                dst.parent.mkdir(parents=True,exist_ok=True)
                if not dst.exists():copyfile(src,dst)
                assert sha(dst)==sha(src)
    e=ControlEnv(bddl_file_name=str(p),has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False,camera_names=['agentview'],camera_widths=256,camera_heights=256,hard_reset=True)
    layout={}
    with np.load(demo,allow_pickle=False) as z:demo_start=z['states'][0].copy()
    try:
        for s in seeds:
            reset(e,s)
            assert not state(e).any()
            assert not np.array_equal(e.get_sim_state()[1:],demo_start[1:])
            layout[s]=sig(e)
        assert len(set(layout.values()))==56
        prev=read(prior/'plan.csv')
        assert all(layout[int(r['seed'])]==r['start'] for r in prev if r['stage']=='eval')
        assert not {layout[s] for s in seeds if s>=201100}.intersection(r['start'] for r in prev)
    finally:e.close()
    fixed(root/'plan.csv',[dict(**r,start=layout[r['seed']],bddl=str(p),spec=sha(p)) for r in allrows])
    print('verified one demonstration, 4 model shards, 32 training and 24 reused locked test starts',sha(root/'plan.csv'))
if __name__=='__main__':prepare()
