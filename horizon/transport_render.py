"""Two real renderings of each fixed action sequence plus separate calibration layouts."""
from pathlib import Path
import numpy as np
import os,sys
from transport_physics import out,source,root,setup,digest,load,sha,read,save
from expand import bddl
from retest_fit import fixed
uuid='GPU-REPLACE-WITH-YOUR-UUID'
def design():
    ph=out/'physics.csv'
    assert sha(ph)=='292e075a276ee773b742dece26028fcacafd1cf345b3d62aebb81740e21a1e76'
    rows=read(ph);d=[]
    for k in (2,3):
        sel=[r for r in source() if int(r['task'])==k and r['placed']=='1']
        hold=[r['seed'] for r in source() if int(r['task'])==k and r['placed']=='0'][:2]
        assert len(sel)==3 and len(hold)==2
        for r in sel:
            for phase in ['plate','home']:
                m,=[x for x in rows if x['seed']==r['seed'] and x['phase']==phase]
                assert m['final']=='1' and (phase=='plate' or m['eligible']=='1') and m['raw']==r['sha256']
                d.append(dict(task=k,seed=int(r['seed']),phase=phase,arm='plate',steps=int(m['steps']),raw=m['raw']))
        for s in hold:
            m,=[x for x in read(root/'episodes.csv') if x['seed']==s and x['arm']=='home']
            assert int(m['n'])>112
            d.append(dict(task=k,seed=int(s),phase='cal',arm='home',steps=113,raw=m['sha256']))
    assert len(d)==16 and len({r['seed'] for r in d})==10
    return d
def path(r):return out/'frames'/f"{r['seed']}_{r['phase']}.npz"
def offsets(r):return np.arange(0,113,16) if r['phase']=='cal' else np.arange(16)*r['steps']//16
def original(r):
    f=root/'raw'/f"{r['seed']}_{r['arm']}.npz";assert sha(f)==r['raw']
    with np.load(f,allow_pickle=False) as z:return {k:z[k] for k in ('text','prompt','ids','actions','states','imagesha','post','positions','contact')}
def check(r):
    f=path(r);x=original(r);ix=offsets(r)
    with np.load(f,allow_pickle=False) as z:
        assert z['rgb'].shape==(len(ix),224,224,3) and z['rgb'].dtype==np.uint8
        assert np.array_equal(z['ix'],ix) and np.array_equal(z['ids'],x['ids'][ix])
        assert str(z['text'])==str(x['text']) and np.array_equal(z['prompt'],x['prompt'])
        equal=[digest(v)==x['imagesha'][j] for j,v in zip(ix,z['rgb'])]
        if r['phase']=='home':assert not any(equal)
        else:assert all(equal)
        return dict(**r,frames=len(ix),ids=digest(z['ids']),rgb=digest(z['rgb']),sha256=sha(f))
def prepare(create):
    inp=['horizon/'+f for f in ['transport_physics.py','transport_render.py','transport_protocol.md','start_transport.sh','entry_setup.py',
        'entry_eval/episodes.csv','entry_eval/twin.csv','transport/physics.csv','expand.py','verify.py','retest_fit.py']]
    inp+=['native/launch.sh','native/policy.py','native/pilot.py','teacher/collect.py','native/model/config.json']
    fixed(out/'render_inputs.csv',[dict(path=f,sha256=sha(Path(f))) for f in inp],create)
    fixed(out/'design.csv',design(),create)
    print('verified design',sha(out/'design.csv'),sha(out/'render_inputs.csv'))
def render():
    from collect import OffScreenRenderEnv,file,reset,frame,contact,image
    (out/'frames').mkdir(exist_ok=True)
    dest=out/'index.csv';done=read(dest) if dest.exists() else []
    todo=design()
    assert {path(r) for r in todo[:len(done)]}==set((out/'frames').iterdir())
    for old,r in zip(done,todo):assert old=={k:str(v) for k,v in check(r).items()}
    for k in (2,3):
        jobs=[r for r in todo[len(done):] if r['task']==k]
        if not jobs:continue
        e=OffScreenRenderEnv(bddl_file_name=str(bddl(file.parent,k)),camera_names=['agentview'],camera_widths=256,camera_heights=256,hard_reset=True)
        try:
            for r in jobs:
                assert r==todo[len(done)]
                reset(e,r['seed']);phase=r['phase'];obs,info=setup(e,'plate' if phase=='plate' else 'home')
                x=original(r);ix=offsets(r);rgb=[];h=[];p=[];c=[];z=[]
                for i in range(r['steps']):
                    st=e.get_sim_state().copy();h.append(st)
                    if phase!='home':np.testing.assert_array_equal(st,x['states'][i])
                    if i in ix:rgb.append(image(obs))
                    obs,_,_,_=e.step(x['actions'][i].tolist())
                    a=frame(e);p.append(a[-2:]);z.append(a[3:9].reshape(2,3));c.append(contact(e))
                if phase=='cal':
                    np.testing.assert_array_equal(np.stack(p),x['post'][:r['steps']])
                else:
                    row,=[v for v in read(out/'physics.csv') if int(v['seed'])==r['seed'] and v['phase']==phase]
                    for key,v in [('states',np.stack(h)),('post',np.stack(p).astype(np.int8)),('contacts',np.stack(c).astype(np.int8)),('xyz',np.stack(z))]:
                        assert digest(v)==row[key],key
                f=path(r);tmp=f.with_suffix('.part.npz');assert not f.exists() and not tmp.exists()
                np.savez(tmp,ix=ix,ids=x['ids'][ix],text=x['text'],prompt=x['prompt'],rgb=np.stack(rgb))
                tmp.replace(f);done.append(check(r));save(dest,done)
                print('rendered',len(done),r['seed'],phase,flush=True)
        finally:e.close()
def audit():
    results=[check(r) for r in design()]
    fixed(out/'index.csv',results,False)
    for r in results:
        if r['phase']=='home':
            a,=[x for x in results if x['phase']=='plate' and x['seed']==r['seed']]
            assert a['ids']==r['ids'] and a['rgb']!=r['rgb']
    assert sum(r['frames'] for r in results)==224
    print('verified transport frames',sha(out/'index.csv'),sum(r['steps'] for r in results))
if __name__=='__main__':
    assert sys.argv[1:] in (['--prepare'],['--run'],['--audit'])
    assert os.environ['CUDA_VISIBLE_DEVICES']==(uuid if sys.argv[1]=='--run' else '-1')
    prepare(sys.argv[1]=='--prepare')
    if sys.argv[1]=='--run':render()
    if sys.argv[1]!='--prepare':audit()
