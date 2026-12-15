"""Paired physical starting point by instruction. No training and no prompt search."""
import os,sys,time,math,hashlib
from pathlib import Path
import numpy as np
from verify import read,save,sha
from expand import tasks,bddl
from branch import validate_goals
from retest_fit import texts,fixed
from draw_check import commands,draws
root=Path('horizon/entry_eval')
window=192
uuid='GPU-REPLACE-WITH-YOUR-UUID'

from entry_setup import seeds,setup,digest,root
arms=['home','plate','near','both','homeAB','plateAB']
def plan():
    return [dict(task=k,seed=s,arm=a,phase=a.removesuffix('AB'),limit=384 if a=='home' else 192,
                 text=tasks[k][1] if a.endswith('AB') else texts(k)[1])
            for k in (2,3) for a in arms for s in seeds(k)]
def path(r):return root/'raw'/f"{r['seed']}_{r['arm']}.npz"
token={};twins={}
def prepare(create):
    assert sha(Path('horizon/access_eval/episodes.csv'))=='0846225c258dd93150c79cc9ebe073a6ea011fee417818eee5eb1d0dd5947e44'
    files=['horizon/'+s for s in ['entry_eval.py','entry_protocol.md','entry_setup.py','entry_eval/twin.csv','start_entry.sh',
        'after_access.sh','expand.py','branch.py','verify.py','draw_check.py','decode_audit.py','retest_fit.py','access_eval/episodes.csv']]
    files+=['native/launch.sh','native/policy.py','native/pilot.py','teacher/collect.py','native/model/config.json','native/model/tokenizer.json']
    fixed(root/'sources.csv',[dict(path=f,sha256=sha(Path(f))) for f in files],create)
    fixed(root/'plan.csv',plan(),create)
    for r in read(root/'twin.csv'):twins[int(r['seed']),r['cell']]=r
    assert len(plan())==96 and len(twins)==64 and len({r['layout'] for r in twins.values()})==16
    assert set(twins)=={(r['seed'],r['phase']) for r in plan()}
    assert sum(r['limit'] for r in plan())==21504
    old={r['layout'] for r in read(Path('horizon/scope_eval/episodes.csv'))}
    assert not old.intersection(r['layout'] for r in twins.values())
    from transformers import LlamaTokenizerFast
    tok=LlamaTokenizerFast.from_pretrained(Path('native/model'))
    for t in sorted({r['text'] for r in plan()}):
        a=tok('In: What action should the robot take to '+t+'?\nOut:',return_tensors='pt').input_ids[0].tolist()
        if a[-1]!=29871:a.append(29871)
        token[t]=a
    assert len(set(map(tuple,token.values())))==len(token)==4
    print('verified entry inputs',sha(root/'sources.csv'),sha(root/'plan.csv'))
def inspect(r):
    f=path(r);s=r['seed'];t=twins[s,r['phase']]
    with np.load(f,allow_pickle=False) as x:
        assert all(str(x[k])==str(v) for k,v in r.items())
        p=x['post'];c=x['contact'];pos=x['positions'];n=len(p)
        assert p.shape==c.shape==(n,2) and np.isin(p,[0,1]).all() and np.isin(c,[0,1]).all()
        assert pos.shape==(n+1,2,3) and np.isfinite(pos).all() and np.isfinite(x['states']).all()
        assert digest(pos[0])==t['state'] and digest(x['states'][0])==t['initial']
        assert np.array_equal(x['pre'][0],[int(t['A']),0])
        assert np.array_equal(x['pre'][1:],p[:-1]) and not p[:-1].all(1).any()
        assert len(x['states'])==len(x['imagesha'])==n and 0<n<=r['limit'] and (n==r['limit'] or p[-1].all())
        np.testing.assert_array_equal(x['u'],np.random.default_rng(100*s+83).random((n,7)))
        np.testing.assert_array_equal(x['prompt'],[token[r['text']]])
        v=p[:window]
        return dict(task=r['task'],seed=s,arm=r['arm'],phase=r['phase'],initial=str(x['initial']),layout=t['layout'],
             n=n,A=int(t['A']),contact=int(c[:window,1].any()),
             move=int((np.linalg.norm(pos[1:window+1,1]-pos[0,1],axis=1)>=.05).any()),placed=int(v[:,1].any()),
             endB=int(v[-1,1]),both=int(v[-1].all()),lostA=int(x['pre'][0,0] and not v[:,0].all()),
             extended=int(p[:,1].any()),sha256=sha(f))
def run():
    from collect import OffScreenRenderEnv,file,reset,frame,contact,image,Native,digest as signature
    table=root/'episodes.csv';rows=read(table) if table.exists() else []
    (root/'raw').mkdir(exist_ok=True)
    assert len(rows)%8==0 and {path(r) for r in rows}==set((root/'raw').iterdir())
    for r,t in zip(rows,plan()):
        assert r=={k:str(v) for k,v in inspect(t).items()}
    pi=Native()
    for offset in range(len(rows),96,8):
        batch=plan()[offset:offset+8];k=batch[0]['task'];pi.ids=pi.prompt(batch[0]['text'])
        cap=batch[0]['limit'];es=[];obs=[];start=time.monotonic();hist=[[] for _ in batch];initial=[]
        noise=np.stack([np.random.default_rng(100*r['seed']+83).random((cap,7)) for r in batch])
        try:
            for r in batch:
                e=OffScreenRenderEnv(bddl_file_name=str(bddl(file.parent,k)),camera_names=['agentview'],camera_widths=256,camera_heights=256,hard_reset=True)
                es.append(e);validate_goals(k,e.env.parsed_problem['goal_state'])
                reset(e,r['seed'])
                o,info=setup(e,r['phase'])
                ref=twins[r['seed'],r['phase']]
                assert all(str(v)==ref[k1] for k1,v in info.items()), (r['seed'],r['phase'],[k1 for k1,v in info.items() if str(v)!=ref[k1]])
                obs.append(o)
                initial.append(signature(e.get_sim_state(),o['agentview_image'],e.robots[0].gripper.current_action,e.env.sim.data.qacc_warmstart))
                assert not frame(e)[-1]
            live=list(range(8))
            for i in range(cap):
                pics=[image(o) for o in obs];actions,ids,stats,logits,_=pi.act(pics,noise[:,i]);again=[]
                for j in live:
                    e=es[j];f=frame(e);state=e.get_sim_state().copy()
                    obs[j],reward,_,_=e.step(actions[j].tolist());after=frame(e)
                    ok=bool(e.check_success());assert ok==bool(reward>0)==bool(after[-2:].all())
                    hist[j].append((state,digest(pics[j]),f[-2:],after[-2:],contact(e),f[3:9],actions[j],ids[j],stats[j],logits[j]))
                    if not ok and i+1<cap:again.append(j)
                    else:
                        data={a:np.stack(b) for a,b in zip('states imagesha pre post contact xyz actions ids stats logits'.split(),zip(*hist[j]))}
                        data['positions']=np.vstack((data.pop('xyz'),after[3:9])).reshape(-1,2,3)
                        dst=path(batch[j]);tmp=dst.with_suffix('.part.npz');assert not dst.exists() and not tmp.exists()
                        np.savez(tmp,**batch[j],**data,initial=initial[j],u=noise[j,:i+1],prompt=pi.ids.cpu().numpy());tmp.replace(dst)
                live=again
                if i%64==0:print('entry',offset,k,batch[0]['arm'],i,round(time.monotonic()-start,2),flush=True)
                if not live:break
            new=[inspect(r) for r in batch]
            assert len({x['initial'] for x in new})==8
            for m in new:
                for old in rows:
                    if int(old['seed'])==m['seed'] and old['phase']==m['phase']:assert old['initial']==m['initial'] and old['layout']==m['layout']
            rows+=new;save(table,rows);print('committed',len(rows),flush=True)
        finally:
            for e in es:e.close()
def flip(v):
    counts={0:1}
    for x in v:
        new={}
        for k,n in counts.items():
            for j in (k+x,k-x):new[j]=new.get(j,0)+n
        counts=new
    return sum(n for k,n in counts.items() if abs(k)>=abs(sum(v)))/2**len(v)

def analysis(rows):
    scores={(int(r['seed']),r['arm']):r for r in rows}
    assert len(rows)==len(scores)==96
    fields=['contact','move','placed','endB','both','lostA']
    summary=[];diffs=[]
    comparisons={'plate-home':(-1,1,0,0,0,0),'near-home':(-1,0,1,0,0,0),'both-near':(0,0,-1,1,0,0),
                 'both-plate':(0,-1,0,1,0,0),'interaction':(1,-1,-1,1,0,0),
                 'plateAB-homeAB':(0,0,0,0,-1,1),'language_diff':(1,-1,0,0,-1,1)}
    for group in ('all','2','3'):
        sub=[s for k in [2,3] if group in ('all',str(k)) for s in seeds(k)]
        for a in arms:
            summary.append(dict(group=group,arm=a,n=len(sub),steps=sum(int(scores[s,a]['n']) for s in sub),
                **{q:sum(int(scores[s,a][q]) for s in sub) for q in fields+['extended']}))
        for field in fields:
            for name,coef in comparisons.items():
                v=[sum(i*int(scores[s,a][field]) for i,a in zip(coef,arms)) for s in sub]
                diffs.append(dict(group=group,metric=field,contrast=name,n=len(sub),delta=sum(v)/len(v),
                  wins=sum(x>0 for x in v),losses=sum(x<0 for x in v),ties=v.count(0),p=flip(v)))
    return summary,diffs

def audit(partial):
    table=root/'episodes.csv';h=sha(table);rows=read(table);n=len(rows)
    assert 0<n<=96 and n%8==0 and (partial or n==96)
    ref={};evidence=[]
    for row,r in zip(rows,plan()):
        assert row=={k:str(v) for k,v in inspect(r).items()}
        with np.load(path(r),allow_pickle=False) as x:
            ids=x['ids'];a=x['actions'];states=x['states'];imgs=x['imagesha']
            key=r['seed'],r['phase']
            init,b,state,pic=ref.setdefault(key,(row['initial'],a,states,imgs))
            assert init==row['initial']
            l=min(len(a),len(b));diff=np.flatnonzero((a[:l]!=b[:l]).any(1))
            stop=int(diff[0])+1 if len(diff) else l
            assert np.array_equal(states[:stop],state[:stop]) and np.array_equal(imgs[:stop],pic[:stop])
            evidence.append(dict(seed=r['seed'],arm=r['arm'],states=stop,cmd_error=commands(ids,a),
                **draws(x['logits'],ids,x['u'],x['stats'],True)))
    assert sha(table)==h
    fixed(root/f'checked_{n}.csv',evidence,True)
    print('verified entry',n,h,sum(int(r['n']) for r in rows),'steps')
    if partial:return
    assert {path(r) for r in rows}==set((root/'raw').iterdir())
    assert len({r['initial'] for r in rows})==len(ref)==64
    summary,diffs=analysis(rows)
    fixed(root/'summary.csv',summary,True);fixed(root/'pairs.csv',diffs,True)
    print([r for r in diffs if r['metric']=='placed' and r['contrast']=='plate-home'])

if __name__=='__main__':
    args=sys.argv[1:]
    assert args in (['--prepare'],['--run'],['--audit'],['--audit','--partial'])
    assert os.environ['CUDA_VISIBLE_DEVICES']==(uuid if args==['--run'] else '-1')
    prepare(args==['--prepare'])
    mock=[dict(**r,n=192,contact=1,move=0,placed=int(r['arm']=='plate'),endB=0,both=0,lostA=0,extended=0) for r in plan()]
    su,di=analysis(mock)
    assert len(su)==18 and len(di)==126 and flip([1]*16)==2**-15 and flip([0,1,-1])==1
    assert [r['delta'] for r in di if r['group']=='all' and r['metric']=='placed']==[1,0,0,-1,-1,0,-1]
    if args==['--run']:run()
    if args[0]=='--audit':audit('--partial' in args)
