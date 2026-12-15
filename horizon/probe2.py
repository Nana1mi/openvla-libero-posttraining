"""Post-screen attribution only, no training. Three matched 32-step interventions, then common behavior."""
from online2_common import *
from original_teacher import question,mode
import time
root=Path('horizon/probe2')
pool=home/'srpo'/'pool';tr=home/'srpo'/'teacher'
labels=['old','ema','new']
offset=256
horizon=cap-offset
window=32
def target(k,first,pre):
    j=int(mode(k,first,pre[None])[0])
    col=1-j if k==0 else j
    assert not pre[col]
    return j,col
def plan():
    root.mkdir(exist_ok=True);(root/'raw').mkdir(exist_ok=True)
    entries=read(tr/'routes.csv')
    assert len(entries)==32
    pool_rows=read(pool/'episodes.csv')
    cases=[]
    for repeat in range(2):
        for r,x in zip(entries,pool_rows):
            if not int(r['sdpo']):continue
            k,s,j,first=map(int,(r['task'],r['seed'],r['rep'],r['first']))
            path=Path(x['file'])
            assert sha(path)==r['student']==x['sha256'] and r['ok']=='0'
            sib=pool_rows[8*k+int(r['sibling'])]
            assert sib['ok']=='1' and sib['seed']==r['seed'] and sib['sha256']==r['teacher']
            with np.load(path,allow_pickle=False) as a:
                pre=a['pre'][offset]
                _,col=target(k,first,pre)
                assert len(a['actions'])==cap
            for arm in labels:
                cases.append(dict(task=k,seed=s,rep=j,t=offset,repeat=repeat,arm=arm,
                  src=str(path),raw=r['student'],first=first,col=col,prior=int(pre.sum()),
                  noise=970000000+s*100+j*2+repeat))
    assert len(cases)==78 and len({r['noise'] for r in cases})==26 and sum(r['prior'] for r in cases)==60
    fixed(root/'plan.csv',cases)
    files=[tr/'routes.csv',pool/'episodes.csv',root/'plan.csv',fit0/'srpo.pt',home/'srpo/fit/srpo.pt',home/'eval/summary.csv']
    files+=[root.parent/f for f in ['probe2.py','probe2.md','probe2_queue.sh','probe2_start.sh','online2_common.py','online2_native.py','original_teacher.py']]
    fixed(root/'source.csv',[dict(file=str(f),sha256=sha(f)) for f in files])
    return read(root/'plan.csv')
def addr(r):
    return root/'raw'/('_'.join(r[k] for k in ('repeat','seed','rep','arm'))+'.npz')
def weights():
    import torch
    v=parent('srpo');r,=read(home/'srpo/fit/updates.csv')
    assert sha(Path(r['path']))==r['sha256']
    s=torch.load(r['path'],map_location='cpu',weights_only=True)
    assert s['step']==20
    return {'old':v['delta'],'ema':v['ema'],'new':s['delta']}
def inspect(r,verify=False):
    f=addr(r)
    with np.load(f,allow_pickle=False) as x:
        assert all(str(x[k])==v for k,v in r.items())
        pre=x['pre'];post=x['post'];n=len(pre)
        assert n<=horizon and (n==horizon or post[-1].all()) and not post[:-1].all(1).any()
        assert not pre.all(1).any() and np.array_equal(pre[1:],post[:-1])
        assert pre[0].sum()==int(r['prior']) and not pre[0,int(r['col'])]
        expected=np.full(n,-1)
        if r['arm']=='ema':expected[:window]=mode(int(r['task']),int(r['first']),pre[:window])
        assert np.array_equal(expected,x['m'])
        assert np.array_equal(x['u'],np.random.default_rng(int(r['noise'])).random((n,7)))
        with np.load(r['src'],allow_pickle=False) as z:
            for name in ('states','grip','imagesha','pre'):assert np.array_equal(z[name][offset],x[name][0])
        kept=int(post[:,pre[0].astype(bool)].all()) if int(r['prior']) else 'NA'
        row=dict(**r,initial=str(x['initial']),n=n,ok=int(post[-1].all()),target=int(post[:,int(r['col'])].any()),kept=kept,
                 end=int(post[-1].sum()),first_action=hashlib.sha256(x['actions'][0].tobytes()).hexdigest(),sha256=sha(f))
        if not verify:return row
        return row,dict(sha256=row['sha256'],cmd_error=commands(x['ids'],x['actions']),**fp32(x['logits'],x['ids'],x['u'],x['stats']))
def run(cases,repeat):
    assert os.environ['CUDA_VISIBLE_DEVICES']==uuid and repeat in (0,1)
    from online2_native import Logged
    from collect import file,OffScreenRenderEnv,reset,image,digest,torch
    table=root/'episodes.csv';rows=read(table) if table.exists() else []
    assert set((root/'raw').iterdir())=={addr(r) for r in rows}
    assert len(rows)>=repeat*39
    for i,r in enumerate(rows):assert r=={k:str(v) for k,v in inspect(cases[i]).items()}
    if len(rows)>=39*(repeat+1):return
    w={k:a.cuda() for k,a in weights().items()}
    pi=Logged()
    for k in range(4):
        batch=[r for r in cases if int(r['repeat'])==repeat and int(r['task'])==k]
        if all(addr(r).exists() for r in batch):continue
        assert not any(addr(r).exists() for r in batch)
        assert cases[len(rows):len(rows)+len(batch)]==batch
        es=[];obs=[];sigs=[];hist=[[] for _ in batch];start=time.monotonic()
        try:
            for r in batch:
                e=OffScreenRenderEnv(bddl_file_name=str(bddl(file.parent,k)),camera_names=['agentview'],camera_widths=256,camera_heights=256,hard_reset=True)
                es.append(e);o=reset(e,int(r['seed']))
                with np.load(r['src'],allow_pickle=False) as x:
                    s,g,a=x['states'],x['grip'],x['actions']
                    for t in range(offset+1):
                        assert np.array_equal(e.get_sim_state(),s[t]) and np.array_equal(e.robots[0].gripper.current_action,g[t])
                        if t<offset:o,*_=e.step(a[t].tolist())
                    assert digest(image(o))==x['imagesha'][offset]
                obs.append(o);sigs.append(digest(e.get_sim_state(),o['agentview_image'],e.robots[0].gripper.current_action,e.env.sim.data.qacc_warmstart))
            assert sigs[::3]==sigs[1::3]==sigs[2::3]
            u=np.stack([np.random.default_rng(int(r['noise'])).random((horizon,7)) for r in batch])
            prompts={-1:pi.prompt(tasks[k][1]),0:pi.prompt(question(k,0)),1:pi.prompt(question(k,1))}
            live=list(range(len(batch)))
            for t in range(horizon):
                pred={j:predicates(es[j],k) for j in live};pics={j:image(obs[j]) for j in live}
                active={j:batch[j]['arm'] if t<window else 'old' for j in live}
                modes={j:target(k,int(batch[j]['first']),pred[j])[0] if active[j]=='ema' else -1 for j in live}
                again=[]
                for b in sorted(set(modes.values())):
                    idx=[j for j in live if modes[j]==b]
                    pi.ids=prompts[b];delta=torch.stack([w[active[j]] for j in idx])
                    a,ids,stats,logits,_,_=pi.act([pics[j] for j in idx],u[idx,t],delta=delta)
                    for m,j in enumerate(idx):
                        e=es[j];state=e.get_sim_state().copy();grip=e.robots[0].gripper.current_action.copy()
                        obs[j],reward,_,_=e.step(a[m].tolist());post=predicates(e,k)
                        assert bool(reward>0)==bool(e.check_success())==bool(post.all())
                        hist[j].append((state,grip,pred[j],post,digest(pics[j]),a[m].copy(),ids[m].copy(),stats[m].copy(),logits[m].copy(),b))
                        if not post.all():again.append(j)
                live=sorted(again)
                if t%64==0:print('roll',repeat,k,t,round(time.monotonic()-start,1),flush=True)
                if not live:break
            for j,r in enumerate(batch):
                d={key:np.stack(v) for key,v in zip('states grip pre post imagesha actions ids stats logits m'.split(),zip(*hist[j]))}
                dst=addr(r);tmp=dst.with_suffix('.part.npz');assert not tmp.exists() and not dst.exists()
                np.savez(tmp,**r,initial=sigs[j],u=u[j,:len(hist[j])],**d);tmp.replace(dst)
                rows.append(inspect(r))
            save(table,rows);print('committed',len(rows),flush=True)
        finally:
            for e in es:e.close()
    assert len(rows)==39*(repeat+1)

def audit(cases,repeat):
    rows=read(root/'episodes.csv');n=len(rows)
    assert n>=39*(repeat+1) and n<=78
    assert set((root/'raw').iterdir())=={addr(r) for r in rows}
    checks=[];starts={}
    for i,r in enumerate(cases[:n]):
        a,b=inspect(r,True)
        assert rows[i]=={k:str(v) for k,v in a.items()}
        assert starts.setdefault((r['seed'],r['rep']),a['initial'])==a['initial']
        checks.append(b)
    assert len(starts)==13
    fixed(root/f'checked_{n}.csv',checks)
    if n<78:print('verified 39');return
    assert read(root/'checked_39.csv')==read(root/'checked_78.csv')[:39]
    pairs=[]
    for i in range(0,78,3):
        group=rows[i:i+3];o=group[0]
        assert [r['arm'] for r in group]==labels and len({r['noise'] for r in group})==1
        for r in group[1:]:
            pairs.append(dict(task=o['task'],seed=o['seed'],rep=o['rep'],repeat=o['repeat'],arm=r['arm'],
                 prior=o['prior'],changed=int(o['first_action']!=r['first_action']),
                 **{k:int(r[k])-int(o[k]) if o[k]!='NA' else 'NA' for k in ['ok','kept','target','end']}))
    fixed(root/'pairs.csv',pairs)
    summary=[]
    for name in labels[1:]:
        for g in ['all','0','1','2','3']:
            for key in ['ok','kept','target','end']:
                v=[r for r in pairs if r['arm']==name and g in ('all',r['task']) and r[key]!='NA']
                keys=sorted({(r['seed'],r['rep']) for r in v})
                effect=[sum(r[key] for r in v if (r['seed'],r['rep'])==x)/2 for x in keys]
                assert len(v)==2*len(keys)
                summary.append(dict(arm=name,group=g,measure=key,starts=len(keys),n=len(v),wins=sum(r[key]>0 for r in v),
                                    losses=sum(r[key]<0 for r in v),ties=sum(r[key]==0 for r in v),mean=sum(effect)/len(keys) if keys else 'NA'))
    fixed(root/'summary.csv',summary);print('verified 78 and 52 paired contrasts')
if __name__=='__main__':
    cases=plan()
    if sys.argv[1]=='--prepare':weights();print('verified 78 planned')
    elif sys.argv[1]=='--run':run(cases,int(sys.argv[2]))
    elif sys.argv[1]=='--audit':audit(cases,int(sys.argv[2]))
    else:raise ValueError(sys.argv)
