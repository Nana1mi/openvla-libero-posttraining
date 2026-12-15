"""Online G=8 from the common initial policy, all frames and 7 action tokens retained."""
import os,sys
from expand import tasks,predicates,progress,bddl,cap
from draw_check import commands,draws
from pathlib import Path
from verify import read,save,sha
import numpy as np,hashlib
root=Path('horizon/original_pool')
stride=1
repeats=8
uuid='GPU-REPLACE-WITH-YOUR-UUID'
def fixed(p,rows):
    if not p.exists():save(p,rows)
    assert read(p)==[{k:str(v) for k,v in r.items()} for r in rows]
def prepare():
    root.mkdir(exist_ok=True)
    train=[dict(task=k,seed=121100+k*100,rep=i,noise=(121100+k*100)*100+i) for k in range(4) for i in range(8)]
    hold=[dict(task=k,seed=122100+k*100+j,noise=(122100+k*100+j)*100+91) for k in range(4) for j in range(8)]
    used={r['seed'] for p in root.parent.glob('*/episodes.csv') if p.parent not in [root,root.parent/'original_eval'] for r in read(p) if 'seed' in r}
    assert not {str(r['seed']) for r in train+hold}&used
    fixed(root/'train.csv',train);fixed(root/'hold.csv',hold)
    files=['horizon/'+s for s in ['original_pool.py','original_protocol.md','start_original.sh','expand.py','draw_check.py','decode_audit.py','verify.py','original_pool/train.csv','original_pool/hold.csv']]+['native/launch.sh','native/policy.py','native/pilot.py','teacher/collect.py','native/model/config.json']
    fixed(root/'source.csv',[dict(path=p,sha256=sha(Path(p))) for p in files])
    print('verified pool inputs',sha(root/'source.csv'))
def check(path,k,s,r):
    with np.load(path,allow_pickle=False) as x:
        n=len(x['reward']);ok=int(x['ok']);assert int(x['task'])==k and int(x['seed'])==s and int(x['rep'])==r
        assert 0<n<=cap and (ok or n==cap)
        assert int((x['post'][-1]==1).all())==ok==int(x['reward'][-1]>0)
        assert not (x['reward'][:-1]>0).any() and not x['post'][:-1].all(1).any()
        np.testing.assert_array_equal(x['pre'][1:],x['post'][:-1])
        np.testing.assert_array_equal(x['u'],np.random.default_rng(100*s+r).random((n,7)))
        ix=np.arange(0,n,stride);np.testing.assert_array_equal(x['idx'],ix)
        assert x['hidden'].shape==(len(ix),7,4096) and x['rgb'].shape==(len(ix),224,224,3)
        assert x['pre'].shape==x['post'].shape==(n,2) and np.isin(x['post'],[0,1]).all()
        np.testing.assert_array_equal(x['imagesha'][ix],[hashlib.sha256(rgb.tobytes()).hexdigest() for rgb in x['rgb']])
        assert x['logits'].shape==(n,7,256) and x['ids'].shape==(n,7)
        assert all(len(x[a])==n for a in ('actions','pre','post','states','imagesha','stats','grip'))
        assert np.isfinite(x['hidden']).all() and np.isfinite(x['logits']).all() and np.isfinite(x['actions']).all()
        assert (np.abs(x['actions'][:,6])==1).all()
        assert x['ids'].min()>=31744 and x['ids'].max()<32000
        return dict(task=k,seed=s,rep=r,initial=str(x['initial']),ok=ok,n=n,frames=len(ix),**progress(k,x['post']),file=str(path),sha256=sha(path))

def collect(pi,k):
    from collect import reset,OffScreenRenderEnv,digest,image,file,time
    path=bddl(file.parent,k);pi.ids=pi.prompt(tasks[k][1]);es=[];obs=[];raw=root/'raw'
    seeds=list(range(121100+100*k,121101+100*k));batch=[(s,r) for s in seeds for r in range(repeats)]
    noise=np.stack([np.random.default_rng(100*s+r).random((cap,7)) for s,r in batch])
    initial=[];hist=[[] for _ in batch];rows=[];start=time.monotonic()
    try:
        for i,(s,r) in enumerate(batch):
            e=OffScreenRenderEnv(bddl_file_name=str(path),camera_names=['agentview'],camera_widths=256,camera_heights=256,hard_reset=True)
            es.append(e);o=reset(e,s);obs.append(o)
            initial.append(digest(e.get_sim_state(),o['agentview_image'],e.robots[0].gripper.current_action,e.env.sim.data.qacc_warmstart))
            assert initial[i]==initial[i-r] and not predicates(e,k).all()
            if not i:print('task',k,sha(path),tasks[k][1],e.env.parsed_problem['goal_state'])
        assert len(set(initial))==len(seeds)
        live=list(range(len(es)))
        for t in range(cap):
            pics=[image(o) for o in obs];act,ids,stats,z,h=pi.act(pics,noise[:,t]);again=[]
            for i in live:
                e=es[i];s,r=batch[i];pre=predicates(e,k);state=e.get_sim_state().copy();grip=e.robots[0].gripper.current_action.copy()
                obs[i],reward,_,_=e.step(act[i].tolist());post=predicates(e,k);ok=int(e.check_success())
                assert ok==int(reward>0)==int(post.all())
                hist[i].append((state,grip,pre,post,digest(pics[i]),act[i],ids[i],stats[i],z[i],reward,
                                h[i].copy() if t%stride==0 else None,pics[i] if t%stride==0 else None))
                if not ok and t+1<cap:again.append(i);continue
                keys='states grip pre post imagesha actions ids stats logits reward hidden rgb'.split()
                data={key:np.stack(v[::stride] if key in ('hidden','rgb') else v) for key,v in zip(keys,zip(*hist[i]))}
                dst=raw/f'{s}_{r}.npz';tmp=dst.with_suffix('.part.npz')
                np.savez(tmp,**data,task=k,seed=s,rep=r,initial=initial[i],ok=ok,u=noise[i,:t+1],idx=np.arange(0,t+1,stride))
                tmp.replace(dst);rows.append(check(dst,k,s,r));hist[i]=None
            live=again
            if t%80==0:print('collect',k,t,len(live),round(time.monotonic()-start,2))
            if not live:break
        assert len(rows)==len(batch)
        print('complete',k,sum(r['ok'] for r in rows),sum(r['first']>0 for r in rows),time.monotonic()-start)
        return sorted(rows,key=lambda row:(row['seed'],row['rep']))
    finally:
        for e in es:e.close()

def main():
    from collect import Native,file
    (root/'raw').mkdir(parents=True,exist_ok=True);p=root/'episodes.csv';rows=read(p) if p.exists() else []
    for r in rows:assert sha(Path(r['file']))==r['sha256']
    assert set((root/'raw').iterdir())=={Path(r['file']) for r in rows}
    assert os.environ['CUDA_VISIBLE_DEVICES']==uuid
    pi=Native()
    for k in range(len(tasks)):
        bddl(file.parent,k);done=[r for r in rows if int(r['task'])==k]
        if done:
            assert [(int(r['seed']),int(r['rep'])) for r in done]==[(s,j) for s in range(121100+100*k,121101+100*k) for j in range(repeats)]
            continue
        rows+=collect(pi,k);save(p,rows);print('committed',len(rows),flush=True)
    assert len(rows)==32 and len({r['initial'] for r in rows})==4


def audit(partial=False):
    rows=read(root/'episodes.csv');n=len(rows)
    assert n%8==0 and 0<n<=32 and (partial or n==32)
    checks=[];seen=set()
    for r,t in zip(rows,read(root/'train.csv')):
        k,s,j=map(int,[t['task'],t['seed'],t['rep']]);p=root/'raw'/f'{s}_{j}.npz'
        assert {key:str(v) for key,v in check(p,k,s,j).items()}==r
        with np.load(p,allow_pickle=False) as x:
            sig=(r['initial'],x['imagesha'][0],x['states'][0].tobytes(),x['grip'][0].tobytes())
            if j==0:ref=sig;assert sig[0] not in seen;seen.add(sig[0])
            assert sig==ref
            checks.append(dict(seed=s,rep=j,ok=r['ok'],n=r['n'],cmd_error=commands(x['ids'],x['actions']),**draws(x['logits'],x['ids'],x['u'],x['stats'],True)))
    fixed(root/f'checked_{n}.csv',checks)
    print('verified pool',n,sum(int(r['n']) for r in rows),sha(root/'episodes.csv'))
if __name__=='__main__':
    prepare()
    if sys.argv[1:]==['--run']:main()
    elif sys.argv[1]=='--audit':audit('--partial' in sys.argv)
    else:assert sys.argv[1:]==['--prepare']
