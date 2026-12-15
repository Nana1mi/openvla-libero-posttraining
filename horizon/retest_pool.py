"""Independent collection, crossed partitions fixed before any rollout."""
import json,sys
from pathlib import Path
import numpy as np
from expand import bddl,cap,check,predicates,stride,tasks
from verify import read,save,sha
from decode_audit import decode

root=Path('horizon/retest_pool')
repeats=4


def design():
    rng=np.random.default_rng(190138)
    rows=[]
    for k in range(4):
        for block in range(2):
            half=rng.permutation([0,0,1,1])
            for i in range(4):
                s=114100+k*100+block*4+i
                order=rng.permutation(4)
                for j in range(4):
                    rows.append(dict(task=k,block=block,seed=s,rep=j,deep=int(half[i]),
                                     wide=int(order[j]//2),noise=100*s+j))
    return rows


def verify_design(rows):
    assert len(rows)==len({r['noise'] for r in rows})==128
    for k in range(4):
        group=[r for r in rows if r['task']==k]
        for a in range(2):
            for name,n in [('wide',2),('deep',4)]:
                x=[r for r in group if r[name]==a]
                assert len(x)==16 and sum(r['block']==0 for r in x)==8
                assert len({r['seed'] for r in x})==16//n
                for s in {r['seed'] for r in x}:
                    assert len({r['rep'] for r in x if r['seed']==s})==n
            for b in range(2):
                assert sum(r['wide']==a and r['deep']==b for r in group)==8
    assert not {str(r['seed']) for r in rows}&{r['seed'] for p in root.parent.glob('*/episodes.csv')
                                              if p.parent!=root for r in read(p) if 'seed' in r}


def fixed(name,rows):
    path=root/name
    if path.exists():assert read(path)==[{k:str(v) for k,v in r.items()} for r in rows]
    else:save(path,rows)


def audit(rows):
    cfg=json.loads(Path('native/model/config.json').read_text())['norm_stats']['libero_10']['action']
    seen={r['initial'] for p in root.parent.glob('*/episodes.csv') if p.parent!=root for r in read(p) if 'initial' in r}
    for r in rows:
        k,s,j=map(int,(r['task'],r['seed'],r['rep']))
        p=root/'raw'/f'{s}_{j}.npz'
        assert r=={key:str(v) for key,v in check(p,k,s,j).items()}
        with np.load(p,allow_pickle=False) as x:
            before=tuple(x[key][0] for key in ('states','grip','rgb','pre'))
            if not j:
                ref=before;sig=r['initial'];assert sig not in seen;seen.add(sig)
            assert sig==r['initial']
            for a,b in zip(before,ref):np.testing.assert_array_equal(a,b)
            assert abs(decode(x['ids'],cfg)-x['actions']).max()<1e-8
            assert np.isfinite(x['states']).all() and np.isfinite(x['stats']).all()


def collect(pi,k,seeds):
    from collect import reset,OffScreenRenderEnv,digest,image,file,time
    path=bddl(file.parent,k);pi.ids=pi.prompt(tasks[k][1]);es=[];obs=[];raw=root/'raw'
    batch=[(s,r) for s in seeds for r in range(repeats)]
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


def main(mode):
    spec=design();verify_design(spec)
    reserved={str(115100+100*k+i) for k in range(4) for i in range(6)}
    for p in root.parent.glob('*/episodes.csv'):
        if p.parent.name!='retest_eval':assert not reserved.intersection(r['seed'] for r in read(p) if 'seed' in r)
    assert sha(Path('horizon/clause_eval/episodes.csv'))=='851f0056993e097868a31bf391b8497077616e73f9d3afb540845327f87894b7'
    assert sha(Path('horizon/clause_protocol.md'))=='066f030ecf78e00a37c3da59df56759976f3b88b2d26a0a8abf9c0cca2cc99f8'
    root.mkdir(exist_ok=True);raw=root/'raw';raw.mkdir(exist_ok=True)
    fixed('design.csv',spec)
    fixed('source.csv',[dict(path=p,sha256=sha(p)) for p in [Path(__file__),Path('horizon/expand.py'),
          Path('native/policy.py'),Path('teacher/collect.py'),Path('native/model/config.json'),root/'design.csv',Path('horizon/retest_protocol.md'),Path('horizon/retest_fit.py'),Path('horizon/retest_eval.py'),Path('horizon/retest_draw.py'),Path('horizon/after_clause.sh'),Path('horizon/start_retest.sh'),Path('horizon/branch_train.py'),Path('horizon/breadth_train.py'),Path('native/fit.py'),Path('native/launch.sh'),Path('pcsd/evaluate.py')]])
    path=root/'episodes.csv';rows=read(path) if path.exists() else []
    assert len(rows)%16==0 and len(rows)<=128
    assert [(int(r['seed']),int(r['rep'])) for r in rows]==[(s['seed'],s['rep']) for s in spec[:len(rows)]]
    if mode=='--partial':
        assert rows and len(rows)<128
        audit(rows)
        import retest_draw
        retest_draw.test();retest_draw.audit('retest_pool')
        assert rows==read(path)
        print('verified partial training episodes',len(rows),sha(path))
        return
    assert set(raw.iterdir())=={Path(r['file']) for r in rows}
    audit(rows)
    if mode=='--check':
        from check_expand import preflight
        preflight()
        try:verify_design([dict(r,wide=0) for r in spec])
        except AssertionError:pass
        else:raise AssertionError('accepted corrupted split')
        print('retest_pool preflight passed',sha(root/'design.csv'));return
    if mode=='--run' and len(rows)<128:
        from collect import Native
        pi=Native()
        for start in range(len(rows),128,16):
            batch=spec[start:start+16];seeds=sorted({r['seed'] for r in batch});assert len(seeds)==4
            new=collect(pi,batch[0]['task'],seeds)
            assert [(r['seed'],r['rep']) for r in new]==[(r['seed'],r['rep']) for r in batch]
            rows.extend(new);save(path,rows)
    assert len(rows)==128
    if mode=='--audit':
        import retest_draw
        retest_draw.test();retest_draw.audit('retest_pool')
        summary=[]
        for k in range(4):
            for name in ('deep','wide'):
                for f in (0,1):
                    sub=[r for r,d in zip(rows,spec) if d['task']==k and d[name]==f]
                    y={s:{r['ok'] for r in sub if r['seed']==s} for s in {r['seed'] for r in sub}}
                    summary.append(dict(task=k,scheme=name,fold=f,layouts=len(y),mixed=sum(len(a)>1 for a in y.values()),
                                        **{a:sum(int(r[a]) for r in sub) for a in ('n','frames','ok')}))
        fixed('audit.csv',summary);print('verified retest_pool',sha(path),len(rows))


if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1] in ('--check','--run','--audit','--partial')
    import os
    assert os.environ['CUDA_VISIBLE_DEVICES']==('GPU-REPLACE-WITH-YOUR-UUID' if sys.argv[1]=='--run' else '-1')
    main(sys.argv[1])
