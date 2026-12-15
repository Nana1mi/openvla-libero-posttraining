"""Use identical within-layout pairs in the broad and narrow two-way arms."""
import os,sys
from pathlib import Path
import numpy as np
import torch
from branch_train import train
from breadth import design,root,verify_design
from expand import check
from verify import read,save,sha

arms=['w2','d2','d4','ws','ds']


def source(mode):
    spec=design();verify_design(spec)
    if mode=='rehearsal':
        pool=Path('horizon/expand')
        assert sha(pool/'episodes.csv')=='c16b1d7b5bbc901da54eb67d0e230ebfcdb7afa4b2eec3cc0eb57d631e403794'
        spec=[dict(r,seed=r['seed']-9000,noise=r['noise']-900000) for r in spec if not r['block']]
    else:
        pool=root
        assert sha(pool/'design.csv')=='83a988bd7c8203afc4f3d61f67d210824c00898fb47c65b4babd0dd593714ad7'
        assert len(read(pool/'audit.csv'))==16
        assert read(pool/'design.csv')==[{k:str(v) for k,v in r.items()} for r in spec]
    rows=read(pool/'episodes.csv');assert len(rows)==len(spec)
    data=[]
    for r,d in zip(rows,spec):
        k,s,j=d['task'],d['seed'],d['rep'];path=pool/'raw'/f'{s}_{j}.npz'
        assert r=={key:str(val) for key,val in check(path,k,s,j).items()}
        with np.load(path,allow_pickle=False) as x:
            ix=x['idx'];data.append(dict(h=x['hidden'],z=x['logits'][ix],ids=x['ids'][ix]))
        d.update(y=int(r['ok']),steps=int(r['n']),frames=int(r['frames']),sig=r['initial'])
    return pool,spec,data


def assign(spec,arm,f):
    key='wide' if arm.startswith('w') else 'deep'
    sub=[i for i,r in enumerate(spec) if r[key]==f]
    assert len(sub)==len(spec)//2
    groups={};weights={};meta=[]
    for i in sub:
        r=spec[i];group=(r['seed'],r['wide'] if arm!='d4' and arm!='ds' else -1)
        groups.setdefault(group,[]).append(i)
    for g,ix in groups.items():
        assert len(ix)==(4 if arm in ('d4','ds') else 2)
        assert len({spec[i]['sig'] for i in ix})==1
        y=np.array([spec[i]['y'] for i in ix],dtype=np.float64)
        a=(y-y.mean())/(y.std()+1e-8)
        for i,v in zip(ix,a):
            weights[i]=float(v);r=spec[i]
            meta.append(dict(arm=arm,fold=f,task=r['task'],seed=r['seed'],rep=r['rep'],pair=g[1],
                             y=r['y'],adv='' if arm.endswith('s') else v,steps=r['steps'],frames=r['frames']))
    return sub,weights,meta


def batch(spec,data,ix,adv):
    def repeat(values):return np.repeat(values,[spec[i]['frames'] for i in ix])
    b={k:np.concatenate([data[i][k] for i in ix]) for k in ('h','z','ids')}
    b.update(w=repeat([1/(len(ix)*spec[i]['frames']) for i in ix]),y=repeat([spec[i]['y'] for i in ix]),
             adv=repeat([adv[i] for i in ix]))
    return {k:torch.as_tensor(v,dtype=torch.float32) for k,v in b.items()}


def initial(b):
    d=torch.zeros(256,4096,requires_grad=True)
    logp=(b['z']+b['h']@d.T).log_softmax(-1)
    chosen=logp.gather(-1,(b['ids'].long()-31744)[...,None]).squeeze(-1)
    loss=-(chosen.mean(1)*b['adv']*b['w']).sum();loss.backward()
    return d.grad.double()


def run(mode,action):
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1' and torch.get_num_threads()<=2
    pool,spec,data=source(mode);out=Path('horizon/breadth_heads')/mode
    sig=[dict(path=p,sha256=sha(p)) for p in [Path(__file__),Path('horizon/branch_train.py'),
         Path('horizon/breadth.py'),pool/'episodes.csv']]
    plan={};meta=[];grads={};details=[];results=[]
    for arm in arms:
        total={}
        for f in (0,1):
            name=f'{arm}_{f}';ix,a,rows=assign(spec,arm,f);meta.extend(rows)
            assert set(a).isdisjoint(total);total.update(a)
            assert len({spec[i]['task'] for i in ix})==4
            if arm in ('w2','d2'):grads[name]=initial(batch(spec,data,ix,a))
            stats=dict(name=name,layouts=len({r['seed'] for r in rows}),episodes=len(ix),
                       ok=sum(r['y'] for r in rows),actions=sum(r['steps'] for r in rows),
                       frames=sum(r['frames'] for r in rows),used=sum(r['y'] if arm.endswith('s') else int(a[i]!=0) for i,r in [(j,spec[j]) for j in ix]))
            assert stats['used']>0 and 0<stats['ok']<len(ix)
            plan[name]=(ix,a,stats)
        assert len(total)==len(spec)
        if arm=='w2':ref=total
        if arm=='d2':assert ref==total
    w=grads['w2_0']+grads['w2_1'];d=grads['d2_0']+grads['d2_1']
    err=float((w-d).norm()/w.norm());assert err<2e-5,err
    print('paired gradient residual',err,flush=True)
    for name in ('w2','d2'):
        a,b=grads[name+'_0'],grads[name+'_1']
        details.append(dict(scheme=name,relative_residual=err,cosine=float((a*b).sum()/(a.norm()*b.norm())),
                            rms_deviation=float((a-b).norm()/2),mean_norm=float((a+b).norm()/2)))
    if action=='--check':
        for _,_,stats in plan.values():print(stats)
        return
    out.mkdir(parents=True,exist_ok=True)
    for filename,rows in [('source',sig),('groups',meta),('gradient',details)]:
        path=out/f'{filename}.csv'
        if path.exists():assert read(path)==[{k:str(v) for k,v in r.items()} for r in rows]
        else:save(path,rows)
    path=out/'updates.csv';done=read(path) if path.exists() else []
    assert [r['name'] for r in done]==list(plan)[:len(done)]
    for j,(name,(ix,a,stats)) in enumerate(plan.items()):
        ck=out/(name+'.pt');folder=out/name;folder.mkdir(exist_ok=True)
        method='sft' if name[:2] in ('ws','ds') else 'grpo'
        trace=folder/f'{method}_trace.csv'
        if j<len(done):
            row=done[j];assert all(str(v)==row[k] for k,v in stats.items())
            assert sha(ck)==row['sha256'] and sha(trace)==row['trace']
            results.append(row);continue
        assert not ck.exists() and not trace.exists()
        b=batch(spec,data,ix,a)
        if method=='sft':b['adv']=b['y']-b['w']@b['y']
        print('start',stats,flush=True);head,row=train(b,{},method,folder)
        assert row['frames']==stats['frames']
        tmp=ck.with_suffix('.part');torch.save(head,tmp);tmp.replace(ck)
        results.append(dict(**stats,**{k:v for k,v in row.items() if k!='frames'},path=str(ck),sha256=sha(ck),trace=sha(trace)))
        save(path,results);del b
    print('finished',mode,len(results),sha(path))


if __name__=='__main__':
    assert len(sys.argv)==3 and sys.argv[1] in ('rehearsal','new') and sys.argv[2] in ('--check','--train')
    run(*sys.argv[1:])
