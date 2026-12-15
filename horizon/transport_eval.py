"""New starts, A retention and B acquisition. Three fixed policies."""
import os,sys,time
from pathlib import Path
import numpy as np
from verify import read,save,sha
from expand import bddl
from branch import validate_goals
from retest_fit import fixed,texts
from draw_check import commands,draws
from entry_setup import setup,digest
from transport_fit import inputs,install,uuid,out
root=Path('horizon/transport_eval')
methods=['base','plate','home']
def plan():
    return [dict(task=k,seed=s,arm=m+'_'+g,method=m,goal=g,text=texts(k)[int(g=='B')]) for k in [2,3]
        for g in ('B','A') for m in methods for s in range(120100+100*k,120108+100*k)]
token={}
prior={r['layout'] for r in read(Path('horizon/entry_eval/twin.csv'))}
def path(r):return root/'raw'/f"{r['seed']}_{r['arm']}.npz"
def prepare(create):
    inputs(False)
    if create:root.mkdir(exist_ok=True)
    f=['horizon/'+name for name in ('transport_eval.py','transport_fit.py','transport_protocol.md','transport/fit_inputs.csv',
         'transport/fits.csv','transport/updates.csv','transport/scales.csv','transport/plate.pt','transport/home.pt',
         'entry_setup.py','entry_eval/twin.csv','draw_check.py','decode_audit.py','branch.py','start_transport.sh')]
    fixed(root/'sources.csv',[dict(path=p,sha256=sha(Path(p))) for p in f],create)
    fixed(root/'plan.csv',plan(),create)
    seeds={str(t['seed']) for t in plan()}
    for p in root.parent.glob('*/episodes.csv'):
        if p.parent!=root:assert not seeds.intersection(r['seed'] for r in read(p) if 'seed' in r)
    assert len(seeds)==16 and len(plan())==96 and len(prior)==16
    fits=read(out/'fits.csv');updates=read(out/'updates.csv')
    assert len(fits)==2 and len(updates)==96 and fits[0]['target']==fits[1]['target']
    for r in fits:
        assert sha(out/(r['arm']+'.pt'))==r['sha256'] and int(r['params'])==131072
        assert float(r['target'])>=1e-5 and abs(float(r['cal_kl'])/float(r['target'])-1)<=.2
    from transformers import LlamaTokenizerFast
    tok=LlamaTokenizerFast.from_pretrained(Path('native/model'))
    for t in sorted({r['text'] for r in plan()}):
        a=tok('In: What action should the robot take to '+t+'?\nOut:',return_tensors='pt').input_ids[0].tolist()
        if a[-1]!=29871:a.append(29871)
        token[t]=a
    assert len(set(map(tuple,token.values())))==len(token)==4
    print('verified eval plan',sha(root/'plan.csv'),sha(root/'sources.csv'))
def measure(c,p,m):
    j=int(m=='B')
    def first(a):return int(a.argmax()+1) if a.any() else 0
    x=first(c[:,j]);y=first(c[:,1-j]);t=first(p[:,j])
    return dict(target_at=t,hit_at=x,other_at=y,placed=int(t>0),end=int(p[-1,j]),both=int(p[-1].all()),
                first=int(x>0 and (not y or x<y)),strict=int(t>0 and (not y or t<y)))
def inspect(r):
    f=path(r)
    with np.load(f,allow_pickle=False) as x:
        assert all(str(x[k])==str(v) for k,v in r.items())
        p=x['post'];c=x['contact'];pos=x['positions'];n=len(p)
        assert p.shape==c.shape==(n,2) and np.isin(p,[0,1]).all() and np.isin(c,[0,1]).all()
        assert pos.shape==(n+1,2,3) and np.isfinite(pos).all() and np.isfinite(x['states']).all()
        assert not x['pre'][0].any() and np.array_equal(x['pre'][1:],p[:-1]) and not p[:-1].all(1).any()
        assert len(x['states'])==len(x['imagesha'])==n and 0<n<=192 and (n==192 or p[-1].all())
        np.testing.assert_array_equal(x['u'],np.random.default_rng(100*r['seed']+93).random((n,7)))
        np.testing.assert_array_equal(x['prompt'],[token[r['text']]])
        return dict(task=r['task'],seed=r['seed'],arm=r['arm'],method=r['method'],goal=r['goal'],initial=str(x['initial']),
             layout=digest(pos[0]),n=n,**measure(c,p,r['goal']),sha256=sha(f))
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
        ad=install(pi,batch[0]['method']) if batch[0]['method']!='base' else None
        cap=192;es=[];obs=[];start=time.monotonic();hist=[[] for _ in batch];initial=[]
        noise=np.stack([np.random.default_rng(100*r['seed']+93).random((cap,7)) for r in batch])
        try:
            for r in batch:
                e=OffScreenRenderEnv(bddl_file_name=str(bddl(file.parent,k)),camera_names=['agentview'],camera_widths=256,camera_heights=256,hard_reset=True)
                es.append(e);validate_goals(k,e.env.parsed_problem['goal_state'])
                reset(e,r['seed'])
                o,info=setup(e,'home')
                assert info['layout'] not in prior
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
                if i%64==0:print('transport',offset,k,batch[0]['arm'],i,round(time.monotonic()-start,2),flush=True)
                if not live:break
            new=[inspect(r) for r in batch]
            assert len({x['initial'] for x in new})==8
            for m in new:
                for old in rows:
                    if int(old['seed'])==m['seed']:assert old['initial']==m['initial'] and old['layout']==m['layout']
            rows+=new;save(table,rows);print('committed',len(rows),flush=True)
        finally:
            for e in es:e.close()
            if ad is not None:ad.remove()
def flip(v):
    counts={0:1}
    for x in v:
        new={}
        for k,n in counts.items():
            for j in (k+x,k-x):new[j]=new.get(j,0)+n
        counts=new
    return sum(n for k,n in counts.items() if abs(k)>=abs(sum(v)))/2**len(v)


def analysis(rows):
    scores={(int(r['seed']),r['method'],r['goal']):r for r in rows}
    assert len(scores)==len(rows)==96
    summary=[];diffs=[]
    fields=['placed','end','strict','first','both']
    for group in ('all','2','3'):
        sub=sorted({int(r['seed']) for r in rows if group in ('all',str(r['task']))})
        for g in ('B','A'):
            for m in methods:
                summary.append(dict(group=group,goal=g,method=m,n=len(sub),steps=sum(int(scores[s,m,g]['n']) for s in sub),
                    **{k:sum(int(scores[s,m,g][k]) for s in sub) for k in fields}))
            for field in fields:
                for a,b in [('home','plate'),('home','base'),('plate','base')]:
                    v=[int(scores[s,a,g][field])-int(scores[s,b,g][field]) for s in sub]
                    diffs.append(dict(group=group,goal=g,metric=field,contrast=a+'-'+b,n=len(sub),delta=sum(v)/len(v),
                      wins=v.count(1),losses=v.count(-1),ties=v.count(0),p=flip(v)))
    return summary,diffs
def audit(partial):
    table=root/'episodes.csv';h=sha(table);rows=read(table);n=len(rows)
    assert 0<n<=96 and n%8==0 and (partial or n==96)
    ref={};evidence=[]
    for row,r in zip(rows,plan()):
        assert row=={k:str(v) for k,v in inspect(r).items()}
        with np.load(path(r),allow_pickle=False) as x:
            ids=x['ids'];a=x['actions'];states=x['states'];imgs=x['imagesha']
            key=r['seed']
            init,b,state,pic=ref.setdefault(key,(row['initial'],a,states,imgs))
            assert init==row['initial']
            l=min(len(a),len(b));diff=np.flatnonzero((a[:l]!=b[:l]).any(1))
            stop=int(diff[0])+1 if len(diff) else l
            assert np.array_equal(states[:stop],state[:stop]) and np.array_equal(imgs[:stop],pic[:stop])
            evidence.append(dict(seed=r['seed'],arm=r['arm'],states=stop,cmd_error=commands(ids,a),
                **draws(x['logits'],ids,x['u'],x['stats'],True)))
    assert sha(table)==h
    fixed(root/f'checked_{n}.csv',evidence,True)
    print('verified transport eval',n,h,sum(int(r['n']) for r in rows),'steps')
    if partial:return
    assert {path(r) for r in rows}==set((root/'raw').iterdir())
    assert len({r['initial'] for r in rows})==len(ref)==16
    summary,diffs=analysis(rows)
    fixed(root/'summary.csv',summary,True);fixed(root/'pairs.csv',diffs,True)
    print([r for r in diffs if r['metric']=='placed' and r['contrast']=='home-plate'])
if __name__=='__main__':
    args=sys.argv[1:]
    assert args in (['--prepare'],['--run'],['--audit'],['--audit','--partial'])
    assert os.environ['CUDA_VISIBLE_DEVICES']==(uuid if args==['--run'] else '-1')
    prepare(args==['--prepare'])
    mock=[dict(**r,n=192,first=1,strict=0,placed=int(r['method']=='home'),end=0,both=0) for r in plan()]
    su,di=analysis(mock)
    assert len(su)==18 and len(di)==90 and flip([1]*16)==2**-15 and flip([0,1,-1])==1
    assert [r['delta'] for r in di if r['group']=='all' and r['goal']=='B' and r['metric']=='placed']==[1,1,0]
    c=np.array([[1,0],[0,1]]);p=c[::-1]
    assert measure(c,p,'B')['strict']==0 and measure(c,p,'A')['strict']==0 and measure(c,c,'A')['strict']==1
    if args==['--run']:run()
    if args[0]=='--audit':audit('--partial' in args)
