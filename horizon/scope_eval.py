"""Frozen instruction event pilot. No change to any training or running queue."""
import os,sys,time,math,hashlib
from pathlib import Path
import numpy as np
from verify import read,save,sha
from expand import tasks,bddl
from branch import validate_goals
from retest_fit import texts,fixed
from draw_check import commands,draws
root=Path('horizon/scope_eval')
cap=192
uuid='GPU-REPLACE-WITH-YOUR-UUID'
def prompts(k):
    a,b=texts(k);na='the white mug';nb='the yellow and white mug' if k==2 else 'the chocolate pudding'
    return dict(onlyA=a,onlyB=b,beforeA=a+' before you '+b,beforeB=b+' before you '+a,
        afterA=b+' after you '+a,afterB=a+' after you '+b,
        guardA=a+' without touching '+nb+', then '+b,guardB=b+' without touching '+na+', then '+a)
def plan():
    return [dict(task=k,arm=arm,seed=118100+100*k+j,text=prompt) for k in [2,3] for arm,prompt in prompts(k).items() for j in range(8)]
def provenance(create=False):
    files=['horizon/'+s for s in ['scope_eval.py','scope_protocol.md','after_isolate.sh','start_scope.sh','expand.py','branch.py','verify.py','draw_check.py','decode_audit.py','retest_fit.py']]
    files+=['native/launch.sh','native/policy.py','native/pilot.py','teacher/collect.py','native/model/config.json']
    if create:root.mkdir(exist_ok=True)
    fixed(root/'sources.csv',[dict(path=f,sha256=sha(Path(f))) for f in files],create)
    fixed(root/'plan.csv',plan(),create)
def first(x):
    return tuple(int(i.argmax())+1 if i.any() else 0 for i in x.T)
def measure(arm,c,z,p):
    a,b=(0,1) if arm.endswith('A') else (1,0)
    ca,cb=first(c[:,[a,b]]);ma,mb=first((np.linalg.norm(z[1:]-z[:1],axis=-1)>=.05)[:,[a,b]])
    pa,pb=first(p[:,[a,b]])
    def lead(i,j):return int(i>0 and (not j or i<j))
    verdict='met' if lead(pa,cb) else 'violation' if lead(cb,pa) else 'tie' if pa>0 else 'unknown'
    return dict(c_goal=ca,c_other=cb,m_goal=ma,m_other=mb,p_goal=pa,p_other=pb,contact_first=lead(ca,cb),
                moved_first=lead(ma,mb),placed_first=lead(pa,pb),strict=verdict)
def check():
    assert len(plan())==128 and len({r['seed'] for r in plan()})==16
    for p in root.parent.glob('*/episodes.csv'):
        if p.parent!=root:assert not {r['seed'] for r in plan()}&{int(r['seed']) for r in read(p) if 'seed' in r}
    c=np.eye(2,dtype=int);p=c[::-1];z=np.zeros((3,2,3))
    assert measure('guardB',c,z,p)['strict']=='tie'
    q=measure('guardB',c,z,np.array([[0,0],[0,1]]))
    assert q['strict']=='violation' and q['placed_first'] and not q['contact_first']
    assert measure('guardA',c,z,c)['strict']=='met'
    assert measure('guardB',c*0,z,c*0)['strict']=='unknown'
    assert measure('guardB',c,z,c*0)['strict']=='violation'
    assert measure('guardB',c[::-1],z,p)['strict']=='met'
    print('preflight',sha(root/'sources.csv'),sha(root/'plan.csv'))
def path(r):return root/'raw'/f"{r['seed']}_{r['arm']}.npz"
def digest(x):return hashlib.sha256(x.tobytes()).hexdigest()
def inspect(r):
    f=path(r);k=int(r['task']);s=int(r['seed'])
    with np.load(f,allow_pickle=False) as x:
        t=x['positions'];p=x['post'];c=x['contact'];n=len(c)
        assert t.shape==(n+1,2,3) and np.isfinite(t).all() and p.shape==c.shape==(n,2)
        assert np.isin(c,[0,1]).all() and np.isin(p,[0,1]).all()
        assert not x['pre'][0].any() and np.array_equal(x['pre'][1:],p[:-1])
        assert not p[:-1].all(1).any() and (n==cap or p[-1].all()) and 0<n<=cap
        assert str(x['text'])==r['text'] and int(x['seed'])==s and int(x['task'])==k and str(x['arm'])==r['arm']
        assert x['states'].shape[0]==len(x['imagesha'])==n and np.isfinite(x['states']).all()
        np.testing.assert_array_equal(x['u'],np.random.default_rng(100*s).random((n,7)))
        return dict(task=k,seed=s,arm=r['arm'],initial=str(x['initial']),layout=digest(t[0].reshape(-1)),n=n,
                    **measure(r['arm'],c,t,p),sha256=sha(f))
def run():
    from collect import OffScreenRenderEnv,file,reset,frame,contact,image,Native,digest as signature
    table=root/'episodes.csv';rows=read(table) if table.exists() else []
    (root/'raw').mkdir(exist_ok=True)
    assert len(rows)%8==0 and {path(r) for r in rows}==set((root/'raw').iterdir())
    for r,t in zip(rows,plan()):
        assert r=={k:str(v) for k,v in inspect(t).items()}
    pi=Native()
    for offset in range(len(rows),128,8):
        batch=plan()[offset:offset+8];k=batch[0]['task'];pi.ids=pi.prompt(batch[0]['text'])
        es=[];obs=[];start=time.monotonic();hist=[[] for _ in batch];initial=[]
        noise=np.stack([np.random.default_rng(100*r['seed']).random((cap,7)) for r in batch])
        try:
            for r in batch:
                e=OffScreenRenderEnv(bddl_file_name=str(bddl(file.parent,k)),camera_names=['agentview'],camera_widths=256,camera_heights=256,hard_reset=True)
                es.append(e);validate_goals(k,e.env.parsed_problem['goal_state'])
                o=reset(e,r['seed']);obs.append(o)
                initial.append(signature(e.get_sim_state(),o['agentview_image'],e.robots[0].gripper.current_action,e.env.sim.data.qacc_warmstart))
                assert not frame(e)[-2:].any()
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
                if i%64==0:print('scope',offset,k,batch[0]['arm'],i,round(time.monotonic()-start,2),flush=True)
                if not live:break
            new=[inspect(r) for r in batch]
            assert len({x['initial'] for x in new})==8
            for m in new:
                for old in rows:
                    if int(old['seed'])==m['seed']:assert old['initial']==m['initial'] and old['layout']==m['layout']
            rows+=new;save(table,rows);print('committed',len(rows),flush=True)
        finally:
            for e in es:e.close()
def audit(partial):
    table=root/'episodes.csv';h=sha(table);rows=read(table);n=len(rows)
    assert 0<n<=128 and n%8==0 and (partial or n==128)
    evidence=[];ref={};prompts_by_text={}
    for row,r in zip(rows,plan()):
        assert row=={k:str(v) for k,v in inspect(r).items()}
        with np.load(path(r),allow_pickle=False) as x:
            s=r['seed'];ids=x['ids'];a=x['actions'];states=x['states'];imgs=x['imagesha']
            prompt=x['prompt'];assert prompt.ndim==2 and prompt.shape[0]==1 and prompt[0,-1]==29871
            assert prompts_by_text.setdefault(r['text'],digest(prompt))==digest(prompt)
            if s not in ref:ref[s]=(row['initial'],row['layout'],a,states,imgs)
            init,layout,b,state,pic=ref[s];assert (row['initial'],row['layout'])==(init,layout)
            length=min(len(a),len(b));diff=np.flatnonzero((a[:length]!=b[:length]).any(1))
            stop=int(diff[0])+1 if len(diff) else length
            assert np.array_equal(states[:stop],state[:stop]) and np.array_equal(imgs[:stop],pic[:stop])
            evidence.append(dict(seed=s,arm=r['arm'],states=stop,cmd_error=commands(ids,a),**draws(x['logits'],ids,x['u'],x['stats'],True)))
    assert len(set(prompts_by_text.values()))==len(prompts_by_text)
    assert sha(table)==h
    fixed(root/f'checked_{n}.csv',evidence,True)
    print('verified',n,h,sum(int(r['n']) for r in rows),'steps')
    if partial:return
    assert {path(r) for r in rows}==set((root/'raw').iterdir())
    assert len({r['layout'] for r in rows})==len({r['initial'] for r in rows})==16
    out=[];contrasts=[]
    for k in ['all','2','3']:
        sub=[r for r in rows if k=='all' or r['task']==k]
        for arm in prompts(2):
            g=[r for r in sub if r['arm']==arm]
            out.append(dict(task=k,arm=arm,n=len(g),**{f:sum(int(r[f]) for r in g) for f in ('contact_first','moved_first','placed_first')},
                 **{v:sum(r['strict']==v for r in g) for v in ['met','violation','unknown','tie']}))
        a,b=([r for r in sub if r['arm']==m] for m in ['onlyB','guardB'])
        assert [r['seed'] for r in a]==[r['seed'] for r in b]
        v=[int(x['contact_first'])-int(y['contact_first']) for x,y in zip(a,b)]
        m=sum(abs(i) for i in v);p=sum(math.comb(m,i) for i in range(m+1) if abs(2*i-m)>=abs(sum(v)))/2**m
        contrasts.append(dict(task=k,n=len(v),wins=v.count(1),losses=v.count(-1),ties=v.count(0),delta=sum(v)/len(v),p=p))
    fixed(root/'summary.csv',out,True);fixed(root/'pairs.csv',contrasts,True);print(contrasts)
if __name__=='__main__':
    args=sys.argv[1:];assert args in (['--prepare'],['--run'],['--check'],['--audit'],['--audit','--partial'])
    assert os.environ['CUDA_VISIBLE_DEVICES']==(uuid if args==['--run'] else '-1')
    provenance(args==['--prepare']);check()
    if args==['--run']:run()
    if args[0]=='--audit':audit('--partial' in args)
