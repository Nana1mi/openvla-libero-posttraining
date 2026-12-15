"""Explore two valid subgoal orders, training on living-room scenes only."""
import time
from pathlib import Path
import numpy as np
import torch
from branch_train import arms,root,teachers,train
from expand import root as pool,tasks,repeats,bddl
from full_groups import prepare,full_episode
from verify import read,save,sha

def requests(k,pre):
    assert k in (2,3) and pre.ndim==2 and pre.shape[1]==2 and np.isin(pre,[0,1]).all()
    assert not pre.all(1).any()
    todo=pre==0
    instruction=tasks[k][1]
    first,second=instruction.split(' and put the ',1)
    return [(instruction+'; next '+part,np.flatnonzero(todo[:,j]))
            for j,part in enumerate((first,'put the '+second))]

def validate_goals(k,goals):
    expected={2:[('porcelain_mug_1','plate_1'),('white_yellow_mug_1','plate_2')],
              3:[('porcelain_mug_1','plate_1'),('chocolate_pudding_1','living_room_table_plate_right_region')]}
    assert [(g[0].lower(),*g[1:]) for g in goals]==[('on',*p) for p in expected[k]]

def score(pi,k,pre,images,ids,predict):
    assert len(images)==len(pre)>0 and ids.shape==(len(pre),7)
    assert ids.min()>=31744 and ids.max()<32000
    req=requests(k,pre);result=np.empty((2,len(pre),7,256),dtype=np.float32);counts=[]
    for j,(prompt,ix) in enumerate(req):
        if not len(ix):continue
        start=time.monotonic();q=predict(pi,images[ix],ids[ix],prompt)
        assert q.shape==(len(ix),7,256) and np.isfinite(q).all()
        result[j,ix]=q;only=ix[pre[ix,1-j]==1];result[1-j,only]=result[j,only]
        counts.append(dict(task=k,prompt=prompt,frames=len(ix),tokens=int(pi.prompt(prompt).shape[1]),seconds=time.monotonic()-start))
    assert sum(c['frames'] for c in counts)==len(pre)+int((pre.sum(1)==0).sum())
    return result,counts

def targets(pi,table,b):
    from fit import predict,prompts
    def query(pi,images,ids,prompt):
        prompts.append(prompt)
        try:return predict(pi,images,ids,-1)
        finally:prompts.pop()
    out=[];cost=[];links=[]
    for k in (2,3):
        part=[r for r in table if int(r['task'])==k];ix=b['task']==k
        rgb=[];aligned=[];offset=0
        for row in part:
            with np.load(row['file']) as x:
                n=len(x['idx']);sl=slice(offset,offset+n);offset+=n
                assert (b['seed'][ix][sl]==int(row['seed'])).all()
                np.testing.assert_array_equal(x['idx'],b['step'][ix][sl])
                np.testing.assert_array_equal(x['pre'][x['idx']],b['pre'][ix][sl])
                rgb.append(x['rgb']);aligned.append(x['ids'][x['idx']])
        np.testing.assert_array_equal(np.concatenate(aligned),b['ids'][ix])
        images=np.concatenate(rgb);pre=b['pre'][ix];ids=b['ids'][ix]
        arr,log=score(pi,k,pre,images,ids,query);cost+=log
        for r in log:print('teacher',r,flush=True)
        only=pre.sum(1)==1;np.testing.assert_array_equal(arr[0,only],arr[1,only]);out.append(arr)
        links.extend(dict(task=k,seed=int(s),traj=int(tr),step=int(t),done0=int(p[0]),done1=int(p[1]))
                     for s,tr,t,p in zip(b['seed'][ix],b['traj'][ix],b['step'][ix],pre))
    save(root/'cost.csv',cost);save(root/'alignment.csv',links)
    return np.concatenate(out,axis=1)

def prepare_train():
    assert len(read(pool/'audit.csv'))==16
    table=[r for r in read(pool/'episodes.csv') if int(r['task']) in (2,3)]
    table.sort(key=lambda r:(int(r['task']),int(r['seed']),int(r['rep'])))
    assert len(table)==32
    b,groups=prepare(table,repeats,full_episode);save(root/'groups.csv',groups)
    if not np.any(b['adv']):raise RuntimeError('no mixed training group; gather more training layouts before comparing GRPO')
    cache=root/'teacher.npz';fingerprint=sha(pool/'episodes.csv');index=root/'teacher_index.csv'
    provenance=dict(source=fingerprint,code=sha(Path(__file__)),predict=sha(Path('native/fit.py')),
                    policy=sha(Path('native/policy.py')),tasks=sha(Path('horizon/expand.py')))
    if index.exists():
        entry,=read(index);assert sha(cache)==entry['sha256'] and all(entry[k]==v for k,v in provenance.items())
        for name in ('cost','alignment'):assert entry[name]==sha(root/f'{name}.csv')
        with np.load(cache) as x:
            for name in ('seed','traj','step','ids','pre'):np.testing.assert_array_equal(x[name],b[name])
            q=x['q']
    else:
        from collect import Native
        pi=Native();q=targets(pi,table,b);del pi
        tmp=cache.with_suffix('.part.npz');np.savez(tmp,q=q,**{k:b[k] for k in ('seed','traj','step','ids','pre')})
        tmp.replace(cache);save(index,[dict(sha256=sha(cache),**provenance,frames=len(b['h']),
                                           cost=sha(root/'cost.csv'),alignment=sha(root/'alignment.csv'))])
    b.update(first=q[0],second=q[1]);assert q.shape==(2,len(b['h']),7,256)
    return {k:torch.as_tensor(v,dtype=torch.float32,device='cuda') for k,v in b.items()}

def train_all():
    ck=root/'ck';ck.mkdir(parents=True,exist_ok=True);b=prepare_train();q=teachers(b)
    multiple=b['pre'].sum(1)==0;assert multiple.any()
    tv=.5*(q['token'].exp()-q['packet'].exp()).abs().sum(-1)
    assert tv[:,0].max()<1e-5
    if (~multiple).any():assert tv[~multiple].max()<1e-5
    print('ambiguous frames',int(multiple.sum()),'teacher TV',tv[multiple].mean().item(),flush=True)
    summary=[];meta=[]
    for arm in arms[1:]:
        head,row=train(b,q,arm,root);summary.append(row);path=ck/f'{arm}.pt'
        if path.exists():torch.testing.assert_close(head,torch.load(path,map_location='cpu',weights_only=True),atol=0,rtol=0)
        else:
            tmp=path.with_suffix('.part');torch.save(head,tmp);tmp.replace(path)
        meta.append(dict(arm=arm,path=str(path),sha256=sha(path)))
    if (root/'weights.csv').exists():assert read(root/'weights.csv')==meta
    save(root/'weights.csv',meta);save(root/'updates.csv',summary)

def evaluate_all():
    from collect import OffScreenRenderEnv,file
    import evaluate as ev
    from rep import run_panel
    def env(k):
        path=bddl(file.parent,k)
        e=OffScreenRenderEnv(bddl_file_name=str(path),camera_names=['agentview'],camera_widths=256,camera_heights=256,hard_reset=True)
        try:validate_goals(k,e.env.parsed_problem['goal_state'])
        except Exception:
            e.close();raise
        return e
    ev.env=env;ev.tasks={k:tasks[k][1] for k in (2,3)}
    meta=read(root/'weights.csv');assert [r['arm'] for r in meta]==arms[1:]
    heads=[torch.zeros(256,4096)]
    for row in meta:
        p=Path(row['path']);assert sha(p)==row['sha256']
        heads.append(torch.load(p,map_location='cpu',weights_only=True))
    spec=[(2,list(range(98100,98106))),(3,list(range(98200,98206)))]
    run_panel(root,arms,torch.stack(heads).cuda(),spec,3)

def main():
    train_all()
    evaluate_all()

if __name__=='__main__':main()
