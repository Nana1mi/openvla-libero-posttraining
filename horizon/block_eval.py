"""Five paired conditions on four fresh eight-layout panels."""
import os,sys,hashlib
from pathlib import Path
import torch
import numpy as np
from block_online import Decoder,shadow,params,frozen,unit,names,tasks,read,save,sha,root as trained
from block_fit import uuid
from breadth_eval import kitchen,bddl,complete,contrast
from verify import compare
import decode_audit

root=Path('horizon/block_eval');width=4
spec=[(k,list(range(110100+k*100,110108+k*100))) for k in range(4)]
expected={s:k for k,ss in spec for s in ss}
plan=[(s,a) for s in expected for a in names]


def check():
    assert len(plan)==160 and len(expected)==32
    for f in root.parent.glob('*/episodes.csv'):
        if f.parent!=root:assert set(expected).isdisjoint(int(r['seed']) for r in read(f) if 'seed' in r)
    assert sha(trained/'rows_valid.csv')=='4b73c869fd013252f7bd5ee5463f192894591879df0bbde75401e9ca91f64961'
    unit();print('checked fresh seeds and decoder',names)


def run():
    assert os.environ['CUDA_VISIBLE_DEVICES']==uuid and not torch.backends.cuda.matmul.allow_tf32
    import evaluate as ev
    from collect import Native,OffScreenRenderEnv,file,frame,contact
    from branch import validate_goals
    pi=Native();w={k:v.cuda() for k,v in frozen().items()};decoder=Decoder(w,*params('cuda'))
    ev.names=names;ev.tasks={k:t[1] for k,t in enumerate(tasks)};ev.out=root/'test';ev.cap=520
    ev.out.mkdir(exist_ok=True);path=root/'episodes.csv';rows=read(path) if path.exists() else []
    n=len(names)*width;assert len(rows)%n==0 and plan[:len(rows)]==[(int(r['seed']),r['arm']) for r in rows]
    assert set(ev.out.iterdir())=={ev.out/f'{s}_{a}.npz' for s,a in plan[:len(rows)]}
    for r in rows:assert sha(ev.out/f"{r['seed']}_{r['arm']}.npz")==r['sha256']
    decoder.install(pi);native=pi.act
    try:
        shadow(pi,decoder)
        meta=[dict(path=str(f),sha256=sha(f)) for f in [Path(__file__),trained/'shadow.csv',trained/'matched.csv',
              *[root.parent/(k+'.py') for k in ('block_online','block_verify','block_fit','block31','breadth_eval')],
              Path('native/policy.py'),Path('pcsd/evaluate.py')]]
        if (root/'source.csv').exists():assert read(root/'source.csv')==meta
        else:save(root/'source.csv',meta)
        def act(pics,u,delta):
            assert delta.shape==(n,1,1)
            return decoder.act(native,pics,u)
        pi.act=act
        for k,seeds in spec:
            ev.frame,ev.contact=(kitchen.frame,kitchen.contact) if k<2 else (frame,contact)
            for j in range(0,len(seeds),width):
                batch=seeds[j:j+width];es=[]
                if any(int(r['seed'])==batch[0] for r in rows):continue
                try:
                    for _ in range(n):
                        e=OffScreenRenderEnv(bddl_file_name=str(bddl(file.parent,k)),camera_names=['agentview'],camera_widths=256,camera_heights=256,hard_reset=True)
                        es.append(e);e._stage_task=k
                        if k<2:kitchen.object_name(e,k)
                        else:validate_goals(k,e.env.parsed_problem['goal_state'])
                    rows.extend(ev.evaluate(pi,es,k,batch,torch.zeros(len(names),1,1)));save(path,rows)
                finally:
                    for e in es:e.close()
    finally:
        pi.act=native;decoder.close()
    assert len(rows)==len(plan)


def audit(partial):
    params('cpu')
    for r in read(root/'source.csv'):assert sha(Path(r['path']))==r['sha256']
    rows=read(root/'episodes.csv');scores={};count=len(rows)//len(names)
    assert count and count%width==0 and (partial or count==32)
    assert [(int(r['seed']),r['arm']) for r in rows]==plan[:count*len(names)]
    assert len({r['initial'] for r in rows})==len({r['layout'] for r in rows})==count
    for f in root.parent.glob('*/episodes.csv'):
        if f.parent==root:continue
        old=read(f)
        for key in ('initial','layout'):assert not {r[key] for r in rows}&{r[key] for r in old if key in r}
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
        scores[s,a]=y
    decode_audit.panels['block_eval']=(110100,names);decode_audit.main('block_eval')
    if partial:return
    from draw_check import audit as draws
    draws('block_eval');pairs=[];summary=[];location=[]
    for k in [-1,0,1,2,3]:
        groups=[ss for t,ss in spec if k==-1 or t==k]
        def panel(loc):return np.array([[scores[s,loc+'_'+m] for m in ('sft','grpo')] for ss in groups for s in ss])
        location.append(dict(task=k,**contrast(panel('internal'),panel('rows'))))
        for a in names:
            outcomes=[scores[s,a] for ss in groups for s in ss]
            summary.append(dict(task=k,arm=a,n=len(outcomes),ok=sum(outcomes)))
            for b in names:
                if a!=b:pairs.append(dict(task=k,arm=a,reference=b,**compare([[scores[s,a]-scores[s,b] for s in ss] for ss in groups])))
    save(root/'summary.csv',summary);save(root/'pairs.csv',pairs);save(root/'location.csv',location)
    print('verified block evaluation',len(rows),summary[:len(names)],location[0])


if __name__=='__main__':
    args=sys.argv[1:]
    if args==['--check']:check()
    elif args==['--run']:run()
    elif args in (['--audit'],['--audit','--partial']):audit('--partial' in args)
    else:raise ValueError(args)
