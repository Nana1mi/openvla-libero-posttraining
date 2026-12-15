"""Paired physical starting point by instruction. No training and no prompt search."""
import os,sys,time,math,hashlib
from pathlib import Path
import numpy as np
from verify import read,save,sha
from expand import tasks,bddl
from branch import validate_goals
from retest_fit import texts,fixed
from draw_check import commands,draws
root=Path('horizon/access_eval')
cap=192
uuid='GPU-REPLACE-WITH-YOUR-UUID'

parent=Path('horizon/scope_eval')
source={int(r['seed']):r for r in read(parent/'episodes.csv') if r['arm']=='onlyA'}
arms=['earlyB','earlyAB','lateB','lateAB']
def plan():
    return [dict(task=k,seed=s,arm=a,phase=a[:4] if a.startswith('late') else 'early',
        text=tasks[k][1] if a.endswith('AB') else texts(k)[1]) for k in (2,3) for a in arms
        for s in range(118100+100*k,118108+100*k)]

def old(s):return parent/'raw'/f'{s}_onlyA.npz'
def prepare(create):
    assert sha(parent/'episodes.csv')=='c70d7fff25aa9f39520dfb6f6812b3c8c5fa6a79e2c9517cbb34b72797be7163'
    assert sha(Path('horizon/scope_review/primary_replay.csv'))=='f97e43240bb34fa9fe46c308fa18982c722a9347ddb4baee9a249f91a35b069a'
    files=['horizon/'+s for s in ['access_eval.py','access_protocol.md','start_access.sh','after_scope.sh',
        'expand.py','branch.py','verify.py','draw_check.py','decode_audit.py','retest_fit.py','scope_eval/episodes.csv',
        'scope_review/primary_replay.csv']]
    files+=['native/launch.sh','native/policy.py','native/pilot.py','teacher/collect.py','native/model/config.json','native/model/tokenizer.json']
    if create:root.mkdir(exist_ok=True)
    fixed(root/'sources.csv',[dict(path=f,sha256=sha(Path(f))) for f in files],create)
    fixed(root/'plan.csv',plan(),create)
    pre=[]
    for s,r in source.items():
        assert sha(old(s))==r['sha256']
        with np.load(old(s),allow_pickle=False) as z:
            assert len(z['post'])==192 and not z['post'][:,1].any()
            pre.append(dict(seed=s,task=r['task'],A=int(z['post'][-1,0]),priorB=int(z['contact'][:,1].any()),sha256=r['sha256']))
    assert len(pre)==16 and sum(r['A'] for r in pre)==11 and sum(r['A'] and not r['priorB'] for r in pre)==9
    fixed(root/'prefix.csv',pre,create)
    assert len(plan())==64 and len({(r['seed'],r['arm']) for r in plan()})==64
    from transformers import LlamaTokenizerFast
    tok=LlamaTokenizerFast.from_pretrained(Path('native/model'))
    for t in sorted({r['text'] for r in plan()}):
        a=tok('In: What action should the robot take to '+t+'?\nOut:',return_tensors='pt').input_ids[0].tolist()
        if a[-1]!=29871:a.append(29871)
        token[t]=a
    assert len(set(map(tuple,token.values())))==len(token)==4
    print('verified access inputs',sha(root/'sources.csv'),sha(root/'plan.csv'))

token={}
def restore(e,r,o,frame,contact,image):
    with np.load(old(r['seed']),allow_pickle=False) as z:
        states,imgs,acts,post,contacts,xyz=[z[f] for f in ('states','imagesha','actions','post','contact','positions')]
    for j,a in enumerate(acts):
        assert np.array_equal(states[j],e.get_sim_state()) and imgs[j]==digest(image(o))
        o,_,_,_=e.step(a.tolist())
        f=frame(e)
        assert np.array_equal(post[j],f[-2:]) and np.array_equal(contacts[j],contact(e))
        assert np.array_equal(xyz[j+1].reshape(-1),f[3:9])
    return o

def path(r):return root/'raw'/f"{r['seed']}_{r['arm']}.npz"
def digest(x):return hashlib.sha256(x.tobytes()).hexdigest()
def inspect(r):
    f=path(r);s=r['seed'];late=r['phase']=='late'
    with np.load(f,allow_pickle=False) as x,np.load(old(s),allow_pickle=False) as z:
        assert all(str(x[k])==str(v) for k,v in r.items())
        p=x['post'];c=x['contact'];pos=x['positions'];n=len(p)
        assert p.shape==c.shape==(n,2) and np.isin(p,[0,1]).all() and np.isin(c,[0,1]).all()
        assert pos.shape==(n+1,2,3) and np.isfinite(pos).all() and np.isfinite(x['states']).all()
        assert np.array_equal(pos[0],z['positions'][-1 if late else 0])
        assert np.array_equal(x['pre'][0],z['post'][-1] if late else z['pre'][0])
        if not late:
            assert str(x['initial'])==source[s]['initial'] and np.array_equal(x['states'][0],z['states'][0]) and x['imagesha'][0]==z['imagesha'][0]
        assert np.array_equal(x['pre'][1:],p[:-1]) and not p[:-1].all(1).any()
        assert len(x['states'])==len(x['imagesha'])==n and 0<n<=cap and (n==cap or p[-1].all())
        np.testing.assert_array_equal(x['u'],np.random.default_rng(100*s+71).random((n,7)))
        np.testing.assert_array_equal(x['prompt'],[token[r['text']]])
        return dict(task=r['task'],seed=s,arm=r['arm'],phase=r['phase'],initial=str(x['initial']),layout=digest(pos[0]),
             n=n,A=int(x['pre'][0,0]),priorB=int(late and z['contact'][:,1].any()),contact=int(c[:,1].any()),
             move=int((np.linalg.norm(pos[1:,1]-pos[0,1],axis=1)>=.05).any()),placed=int(p[:,1].any()),endB=int(p[-1,1]),
             both=int(p[-1].all()),lostA=int(x['pre'][0,0] and not p[:,0].all()),sha256=sha(f))
def run():
    from collect import OffScreenRenderEnv,file,reset,frame,contact,image,Native,digest as signature
    table=root/'episodes.csv';rows=read(table) if table.exists() else []
    (root/'raw').mkdir(exist_ok=True)
    assert len(rows)%8==0 and {path(r) for r in rows}==set((root/'raw').iterdir())
    for r,t in zip(rows,plan()):
        assert r=={k:str(v) for k,v in inspect(t).items()}
    pi=Native()
    for offset in range(len(rows),64,8):
        batch=plan()[offset:offset+8];k=batch[0]['task'];pi.ids=pi.prompt(batch[0]['text'])
        es=[];obs=[];start=time.monotonic();hist=[[] for _ in batch];initial=[]
        noise=np.stack([np.random.default_rng(100*r['seed']+71).random((cap,7)) for r in batch])
        try:
            for r in batch:
                e=OffScreenRenderEnv(bddl_file_name=str(bddl(file.parent,k)),camera_names=['agentview'],camera_widths=256,camera_heights=256,hard_reset=True)
                es.append(e);validate_goals(k,e.env.parsed_problem['goal_state'])
                o=reset(e,r['seed'])
                assert signature(e.get_sim_state(),o['agentview_image'],e.robots[0].gripper.current_action,e.env.sim.data.qacc_warmstart)==source[r['seed']]['initial']
                if r['phase']=='late':o=restore(e,r,o,frame,contact,image)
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
                if i%64==0:print('access',offset,k,batch[0]['arm'],i,round(time.monotonic()-start,2),flush=True)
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
    pref=read(root/'prefix.csv')
    scores={(int(r['seed']),r['arm']):r for r in rows}
    assert len(rows)==len(scores)==64
    diffs=[];summary=[]
    fields=['contact','move','placed','endB','both','lostA']
    for group in ['all','2','3','clean']:
        seeds=[int(r['seed']) for r in pref if group in ('all',r['task']) or group=='clean' and r['A']=='1' and r['priorB']=='0']
        for a in arms:
            summary.append(dict(group=group,arm=a,n=len(seeds),steps=sum(int(scores[s,a]['n']) for s in seeds),
                **{q:sum(int(scores[s,a][q]) for s in seeds) for q in fields}))
        for field in fields:
            for name,coef in zip(['B_late_early','AB_late_early','early_B_AB','late_B_AB','interaction'],
                                [(-1,0,1,0),(0,-1,0,1),(1,-1,0,0),(0,0,1,-1),(-1,1,1,-1)]):
                v=[sum(i*int(scores[s,a][field]) for i,a in zip(coef,arms)) for s in seeds]
                diffs.append(dict(group=group,metric=field,contrast=name,n=len(seeds),delta=sum(v)/len(v),
                  wins=sum(x>0 for x in v),losses=sum(x<0 for x in v),ties=v.count(0),p=flip(v)))
    return summary,diffs

def audit(partial):
    table=root/'episodes.csv';h=sha(table);rows=read(table);n=len(rows)
    assert 0<n<=64 and n%8==0 and (partial or n==64)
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
    print('verified access',n,h,sum(int(r['n']) for r in rows),'steps')
    if partial:return
    assert {path(r) for r in rows}==set((root/'raw').iterdir())
    assert len({r['initial'] for r in rows})==len(ref)==32
    summary,diffs=analysis(rows)
    fixed(root/'summary.csv',summary,True);fixed(root/'pairs.csv',diffs,True)
    print([r for r in diffs if r['metric']=='placed' and r['contrast']=='B_late_early'])

if __name__=='__main__':
    args=sys.argv[1:]
    assert args in (['--prepare'],['--run'],['--audit'],['--audit','--partial'])
    assert os.environ['CUDA_VISIBLE_DEVICES']==(uuid if args==['--run'] else '-1')
    prepare(args==['--prepare'])
    mock=[dict(**r,n=192,contact=1,move=0,placed=int(r['arm']=='lateB'),endB=0,both=0,lostA=0) for r in plan()]
    su,di=analysis(mock)
    assert len(su)==16 and len(di)==120 and flip([1]*16)==2**-15 and flip([0,1,-1])==1
    assert [r['delta'] for r in di if r['group']=='all' and r['metric']=='placed']==[1,0,0,1,1]
    if args==['--run']:run()
    if args[0]=='--audit':audit('--partial' in args)
