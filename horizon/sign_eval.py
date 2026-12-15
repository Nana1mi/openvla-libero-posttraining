"""Closed-loop, paired advantage sign ablation on four tasks."""
import sys,hashlib
from pathlib import Path
import numpy as np
import torch
from verify import read,save,sha
from expand import tasks,bddl
from branch_audit import order
from kitchen_events import events
import stage_eval as kitchen
import decode_audit

root=Path('horizon/sign_eval')
methods=['fail','win','d4','ds']
names=['base']+[f'{a}_{j}' for a in methods for j in range(2)]
spec=[(k,list(range(112100+100*k,112106+100*k))) for k in range(4)]
expected={s:k for k,seeds in spec for s in seeds}


def weights(mode):
    import sign_audit
    assert mode=='new'
    assert sha(root.parent/'sign_split/new/updates.csv')=='1aa6a316f4500b7c5b77c472bbc6d455583239bf11e9197e720d224bfd13e4db'
    assert sha(root.parent/'breadth_heads/new/updates.csv')=='fe2a9ae1769f8b230a597a44231f8d8cfbd18c6698c6d40e66107aecedb34235'
    tensors,_=sign_audit.load(mode)
    table=read(root.parent/'sign_split/new/updates.csv')+read(root.parent/'breadth_heads/new/updates.csv')
    heads=[torch.zeros(256,4096)];meta=[]
    for name in names[1:]:
        r,=[q for q in table if q['name']==name]
        h=tensors[tuple(name.split('_'))][0].float()
        assert h.shape==(256,4096) and h.isfinite().all() and not h.requires_grad
        heads.append(h);meta.append(dict(arm=name,path=r['path'],sha256=r['sha256']))
    assert len({r['sha256'] for r in meta})==8
    sources=[root.parent/f for f in ('sign_eval.py','sign_protocol.md','start_sign.sh','after_prompt.sh','sign_split/new/updates.csv','breadth_heads/new/updates.csv','sign_audit.py','verify.py','draw_check.py','decode_audit.py','stage_eval.py','expand.py','branch.py','kitchen_events.py','branch_audit.py')]
    sources.extend(map(Path,['native/launch.sh','pcsd/evaluate.py','teacher/collect.py']))
    src=[dict(path=str(p),sha256=sha(p)) for p in sources]
    for path,rows in [(root/'source.csv',src),(root/'weights.csv',meta)]:
        if path.exists():assert read(path)==rows
        else:
            assert sys.argv[1:]==['--prepare'] and not (root/'episodes.csv').exists()
            root.mkdir(exist_ok=True);save(path,rows)
    print('inputs',sha(root/'source.csv'),sha(root/'weights.csv'))
    return torch.stack(heads),meta


def complete(k,pre,post,y):
    assert np.isin(post,[0,1]).all() and np.isin(pre,[0,1]).all() and not pre.all(1).any()
    np.testing.assert_array_equal(pre[1:],post[:-1]);assert not post[:-1].all(1).any()
    assert y==int(post[-1].all())
    if k<2:assert events(k,pre,post)['ok']==y
    else:assert (order(post)[0]>0)==bool(post.any())


def contrast(a,b):
    assert a.shape==b.shape and a.shape[1]==2
    diff=a.astype(int)-b.astype(int);assert np.isin(diff,[-1,0,1]).all()
    v=diff.sum(1);dist={0:1}
    for x in abs(v):
        nxt={}
        for s,n in dist.items():
            for z in (s+int(x),s-int(x)):nxt[z]=nxt.get(z,0)+n
        dist=nxt
    p=sum(n for s,n in dist.items() if abs(s)>=abs(v.sum()))/(2**len(v))
    return dict(layouts=len(v),delta=float(diff.mean()),fold0=float(diff[:,0].mean()),fold1=float(diff[:,1].mean()),
                wins=int((v>0).sum()),losses=int((v<0).sum()),ties=int((v==0).sum()),p_signflip=p)


def preflight(mode):
    h,_=weights(mode);assert h.shape==(9,256,4096)
    assert len(expected)==24 and len(names)==9
    for path in root.parent.glob('*/episodes.csv'):
        if path.parent!=root:assert not set(expected)&{int(r['seed']) for r in read(path) if 'seed' in r}
    rows=read(Path('horizon/expand/episodes.csv'))
    for r in rows:
        assert sha(Path(r['file']))==r['sha256']
        with np.load(r['file'],allow_pickle=False) as x:
            k=int(r['task']);y=int(r['ok']);complete(k,x['pre'],x['post'],y)
            try:complete(k,x['pre'],x['post'],1-y)
            except AssertionError:pass
            else:raise AssertionError('wrong label accepted')
    a=np.ones((24,2),dtype=int);b=np.zeros_like(a)
    assert contrast(a,b)['p_signflip']==2**-23
    a[:,1]=0;b[:,1]=1;assert contrast(a,b)['ties']==24 and contrast(a,b)['p_signflip']==1
    print('passed',mode,len(rows),'training episodes and inverted labels; paired cluster tests')


def run():
    import evaluate as ev
    from collect import OffScreenRenderEnv,file,frame,contact,Native
    from branch import validate_goals
    def env(k):
        e=OffScreenRenderEnv(bddl_file_name=str(bddl(file.parent,k)),camera_names=['agentview'],
                             camera_widths=256,camera_heights=256,hard_reset=True)
        try:
            e._stage_task=k
            if k<2:kitchen.object_name(e,k)
            else:validate_goals(k,e.env.parsed_problem['goal_state'])
        except Exception:
            e.close();raise
        return e
    w,meta=weights('new');root.mkdir(exist_ok=True)
    dest=root/'weights.csv'
    if dest.exists():assert read(dest)==meta
    else:save(dest,meta)
    ev.names=names;ev.tasks={k:t[1] for k,t in enumerate(tasks)};ev.cap=520
    ev.out=root/'test';ev.out.mkdir(exist_ok=True)
    table=root/'episodes.csv';rows=read(table) if table.exists() else []
    planned=[(s,a) for s in expected for a in names]
    assert len(rows)%18==0 and [(int(r['seed']),r['arm']) for r in rows]==planned[:len(rows)]
    assert set(ev.out.iterdir())=={ev.out/f'{s}_{a}.npz' for s,a in planned[:len(rows)]}
    for r in rows:assert sha(ev.out/f"{r['seed']}_{r['arm']}.npz")==r['sha256']
    pi=Native();w=w.cuda()
    for k,seeds in spec:
        ev.frame,ev.contact=(kitchen.frame,kitchen.contact) if k<2 else (frame,contact)
        for i in range(0,6,2):
            batch=seeds[i:i+2]
            if any(int(r['seed'])==batch[0] for r in rows):continue
            es=[]
            try:
                for _ in range(18):es.append(env(k))
                rows.extend(ev.evaluate(pi,es,k,batch,w));save(table,rows)
            finally:
                for e in es:e.close()
    assert len(rows)==216


def audit(partial):
    _,meta=weights('new');assert read(root/'weights.csv')==meta
    rows=read(root/'episodes.csv');count=len(rows)//9
    assert count and count%2==0 and (partial or count==24)
    assert [(int(r['seed']),r['arm']) for r in rows]==[(s,a) for s in list(expected)[:count] for a in names]
    assert len({r['initial'] for r in rows})==len({r['layout'] for r in rows})==count
    for path in root.parent.glob('*/episodes.csv'):
        if path.parent!=root:assert not {r['initial'] for r in rows}&{r['initial'] for r in read(path) if 'initial' in r}
    for r in rows:
        s=int(r['seed']);k=expected[s];a=r['arm'];n=int(r['n']);y=int(r['ok'])
        path=root/'test'/f'{s}_{a}.npz';assert sha(path)==r['sha256'] and int(r['task'])==k
        with np.load(path,allow_pickle=False) as x:
            assert 0<n<=520 and (y or n==520) and y==int(x['ok'])==int(x['reward'][-1]>0)
            assert not (x['reward'][:-1]>0).any() and str(x['initial'])==r['initial']
            assert x['logits'].shape==(n,7,256) and np.isfinite(x['logits']).all()
            assert x['pre'].shape==x['post'].shape==(n,8 if k<2 else 11)
            assert x['contact'].shape==(n,1 if k<2 else 2) and np.isin(x['contact'],[0,1]).all()
            assert hashlib.sha256(x['pre'][0,3:9].tobytes()).hexdigest()==r['layout']
            np.testing.assert_array_equal(x['u'],np.random.default_rng(100*s).random((n,7)))
            complete(k,x['pre'][:,-2:],x['post'][:,-2:],y)
            first=tuple(x[t][0] for t in ('states','imagesha','pre','contact'))
            if a=='base':ref=first;ident=(r['initial'],r['layout'])
            assert ident==(r['initial'],r['layout'])
            for v,b in zip(first,ref):np.testing.assert_array_equal(v,b)
    decode_audit.panels['sign_eval']=(112100,names);decode_audit.main('sign_eval')
    import draw_check
    digest=sha(root/'episodes.csv')
    assert read(root/'episodes.csv')==rows
    draw_check.test();draw_check.audit('sign_eval')
    assert sha(root/'episodes.csv')==digest
    if partial:return
    assert set((root/'test').iterdir())=={root/'test'/(r['seed']+'_'+r['arm']+'.npz') for r in rows}
    scores=np.array([int(r['ok']) for r in rows]).reshape(24,9)
    panel={a:scores[:,1+i*2:3+i*2] for i,a in enumerate(methods)}
    panel['base']=np.repeat(scores[:,:1],2,axis=1);pairs=[];summary=[]
    for k in [-1,0,1,2,3]:
        use=np.array([k==-1 or t==k for t in expected.values()])
        for a,x in panel.items():
            summary.append(dict(task=k,method=a,layouts=int(use.sum()),rate=float(x[use].mean()),
                                fold0=int(x[use,0].sum()),fold1=int(x[use,1].sum())))
            for b,y in panel.items():
                if a!=b:pairs.append(dict(task=k,method=a,reference=b,**contrast(x[use],y[use])))
    save(root/'summary.csv',summary);save(root/'pairs.csv',pairs)
    print('verified sign evaluation',len(rows),[r for r in pairs if r['method']=='fail' and r['reference']=='win'])


if __name__=='__main__':
    args=sys.argv[1:]
    import os
    if args==['--run']:
        assert os.environ['CUDA_VISIBLE_DEVICES']=='GPU-REPLACE-WITH-YOUR-UUID'
    else:assert os.environ['CUDA_VISIBLE_DEVICES']=='-1' and torch.get_num_threads()<=2
    if args==['--prepare']:preflight('new')
    elif args==['--check']:preflight('new')
    elif args==['--run']:run()
    elif args in (['--audit'],['--audit','--partial']):audit('--partial' in args)
    else:raise ValueError(args)
