"""Matched six-arm kitchen evaluation; action grouping affects training only."""
from pathlib import Path
import sys
import numpy as np
import torch
from verify import read,save,sha,compare
import stage_eval as kitchen
from expand import bddl,tasks

root=Path('horizon/pair_eval')
model=Path('horizon/pair_mass')
base=Path('horizon/risk_train/kitchen')
names=['base','sft','grpo','adjacent','rank','matched']
spec=[(k,list(range(105100+100*k,105108+100*k))) for k in (0,1)]
expected={s:k for k,ss in spec for s in ss}


def weights():
    assert sha(Path('horizon/stage_eval.py'))=='f62466b5e3da95bb064aa8c8bf0a364fa953addb2583ba79ba67b6aaaefb5095'
    assert sha(Path('horizon/rep.py'))=='9d6bff18a900f35658847c8e6c172614b68e5e0dc078d3633913b9602ec7def9'
    assert sha(model/'summary.csv')=='892164fdc06b79f7a54c6ccc36a60858bcda1c59f6ca2536e439ce008c5d014c'
    assert sha(model/'matched.csv')=='2d545fb8d98a675875e58ab8dc11b7b128b2a2ab7116a9accf12a28385b337c1'
    assert sha(model/'updates.csv')=='4485b4fcbc0c82ed0f15334bfabb4797ee4e0a16c59a91b516fb0e24a112164f'
    assert sha(base/'updates.csv')=='65921a12685475ed3ae2d8364bba5fa54a0a3cdcfe615ee5b3312562082e1c2e'
    source=sha(Path('horizon/expand/episodes.csv'))
    assert source==read(base/'inputs.csv')[0]['source']==read(model/'inputs.csv')[0]['source']
    assert not set(expected).intersection(kitchen.expected)
    assert not set(expected).intersection(int(r['seed']) for r in kitchen.training())
    summary={r['arm']:r for r in read(model/'summary.csv')}
    match,=read(model/'matched.csv')
    assert match['source']==source and match['code']==sha(Path('horizon/pair_blend.py'))
    assert abs(float(match['alpha'])*float(summary['rank']['redistributed'])-float(summary['adjacent']['redistributed']))<1e-10
    rows=read(base/'updates.csv')[:2]+read(model/'updates.csv')+[match]
    assert [r['arm'] for r in rows]==names[1:]
    heads=[torch.zeros(256,4096)];meta=[]
    for r in rows:
        a=r['arm'];p=Path(r['path']);folder=base if a in ('sft','grpo') else model
        assert sha(p)==r['sha256'] and sha(folder/(a+'_trace.csv'))==r['trace']
        assert int(r['frames'])==1651 and int(r['steps'])==64 and 0<float(r['kl'])<=.006001
        if a=='matched':v=float(match['verified_kl'])
        else:
            checks=[row for row in read(folder/'verified.csv') if row['arm']==a]
            assert [(x['seed'],x['rep'],x['frames']) for x in checks]==[(x['seed'],x['rep'],x['frames']) for x in kitchen.training()]
            v=np.mean([float(x['kl']) for x in checks])
        assert abs(v-float(r['kl']))<1e-6
        w=torch.load(p,map_location='cpu',weights_only=True)
        assert w.dtype==torch.float32 and w.shape==(256,4096) and torch.isfinite(w).all()
        heads.append(w);meta.append(dict(arm=a,path=str(p),sha256=r['sha256']))
    assert len({r['sha256'] for r in meta})==5
    return torch.stack(heads),meta


def run():
    from collect import OffScreenRenderEnv,file
    import evaluate as ev
    from rep import run_panel
    def env(k):
        e=OffScreenRenderEnv(bddl_file_name=str(bddl(file.parent,k)),camera_names=['agentview'],
                             camera_widths=256,camera_heights=256,hard_reset=True)
        e._stage_task=k
        try:kitchen.object_name(e,k)
        except Exception:
            e.close();raise
        return e
    ev.env,ev.frame,ev.contact=env,kitchen.frame,kitchen.contact
    ev.tasks={k:tasks[k][1] for k in (0,1)}
    heads,meta=weights()
    if (root/'weights.csv').exists():assert read(root/'weights.csv')==meta
    else:save(root/'weights.csv',meta)
    # Create fresh simulator instances for each batch. Reused instances can reset differently.
    path=root/'episodes.csv'
    existing=read(path) if path.exists() else []
    assert len(existing)%24==0
    for k,ss in spec:
        for i in (0,4):
            batch=ss[i:i+4]
            subset=[r for r in existing if int(r['seed']) in batch]
            if subset:
                assert [(int(r['seed']),r['arm']) for r in subset]==[(s,a) for s in batch for a in names]
                for r in subset:assert sha(root/'test'/f"{r['seed']}_{r['arm']}.npz")==r['sha256']
            else:assert not any((root/'test'/f'{s}_{a}.npz').exists() for s in batch for a in names)
    # run_panel creates and closes its environment list per spec entry.
    run_panel(root,names,heads.cuda(),[(k,ss[i:i+4]) for k,ss in spec for i in (0,4)],4)


def audit(partial):
    import decode_audit,hashlib
    _,meta=weights();assert read(root/'weights.csv')==meta
    rows=read(root/'episodes.csv');seeds=sorted(set(int(r['seed']) for r in rows))
    assert len(seeds) in (4,8,12,16) and seeds==list(expected)[:len(seeds)] and (partial or len(seeds)==16)
    assert len(rows)==6*len(seeds) and len({r['layout'] for r in rows})==len({r['initial'] for r in rows})==len(seeds)
    seen=kitchen.training()+read(kitchen.root/'episodes.csv')
    assert not {r['initial'] for r in rows}&{r['initial'] for r in seen}
    details=[];scores={}
    for s in seeds:
        batch=[r for r in rows if int(r['seed'])==s];scores[s]={};k=expected[s]
        assert [r['arm'] for r in batch]==names and len({(r['initial'],r['layout']) for r in batch})==1
        u=np.random.default_rng(100*s).random((520,7))
        for r in batch:
            a=r['arm'];p=root/'test'/f'{s}_{a}.npz';n=int(r['n']);y=int(r['ok'])
            assert int(r['task'])==k and sha(p)==r['sha256'] and 0<n<=520 and (y or n==520)
            with np.load(p,allow_pickle=False) as x:
                assert str(x['initial'])==r['initial'] and x['post'].shape==x['pre'].shape==(n,8)
                assert hashlib.sha256(x['pre'][0,3:9].tobytes()).hexdigest()==r['layout']
                info=kitchen.events(k,x['pre'][:,-2:],x['post'][:,-2:])
                assert info['ok']==y==int(x['ok'])==int(x['reward'][-1]>0)
                assert not (x['reward'][:-1]>0).any() and x['post'][-1,-2:].sum()==int(r['goals'])
                assert x['contact'].shape==(n,1) and np.isin(x['contact'],[0,1]).all()
                assert x['logits'].shape==(n,7,256) and np.isfinite(x['logits']).all()
                assert x['ids'].shape==(n,7) and len(x['states'])==len(x['imagesha'])==n
                np.testing.assert_array_equal(x['u'],u[:n]);ini=[x[v][0] for v in ('states','imagesha','pre','contact')]
                if a=='base':ref=ini
                for l,b in zip(ini,ref):np.testing.assert_array_equal(l,b)
                scores[s][a]=y;details.append(dict(task=k,seed=s,arm=a,**info))
    decode_audit.panels['pair_eval']=(105100,names);decode_audit.main('pair_eval')
    save(root/f'events_{len(rows)}.csv',details)
    if partial:return
    pairs=[];summary=[]
    for group,ks in [('all',[0,1]),('drawer',[0]),('microwave',[1])]:
        for a in names:
            sub=[r for r in details if r['task'] in ks and r['arm']==a]
            summary.append(dict(group=group,arm=a,n=len(sub),ok=sum(r['ok'] for r in sub)))
            if a!='adjacent':pairs.append(dict(group=group,reference=a,**compare([[scores[s]['adjacent']-scores[s][a] for s in spec[k][1]] for k in ks])))
    save(root/'summary.csv',summary);save(root/'pairs.csv',pairs)
    print('adjacent vs grpo',[r for r in pairs if r['reference']=='grpo'])


if __name__=='__main__':
    if sys.argv[1:]==['--check']:print('preflight',weights()[0].shape)
    elif '--audit' in sys.argv:audit('--partial' in sys.argv)
    else:
        assert len(sys.argv)==1
        run()
