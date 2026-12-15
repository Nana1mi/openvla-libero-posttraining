"""Paired policy probes for the same partial closure. No updates or goal-based stopping."""
import time,math
from reopen_common import *
from draw_check import commands,draws
def plan():
    return [dict(**r,arm=m,request=text(k,m)) for k in (0,1) for m in arms for r in inputs() if int(r['task'])==k]
def noise(r):return np.random.default_rng(int(r['seed'])*100+84).random((160,7))
token={};base={}
def prepare():
    from transformers import LlamaTokenizerFast
    tok=LlamaTokenizerFast.from_pretrained(Path('native/model'))
    for t in sorted({r['request'] for r in plan()}):
        a=tok('In: What action should the robot take to '+t+'?\nOut:',return_tensors='pt').input_ids[0].tolist()
        if a[-1]!=29871:a.append(29871)
        token[t]=a
    assert len(set(map(tuple,token.values())))==len(token)==6
    fixed(out/'starts.csv',inputs())
    ph=read(out/'physical.csv');assert len(ph)==32
    for r in ph:
        f=dest(r,r['arm']);assert sha(f)==r['sha256']
        with np.load(f,allow_pickle=False) as z:
            assert all(str(v)==r[k] for k,v in score(int(r['task']),z['b'],z['q']).items())
            assert base.setdefault(r['seed'],float(r['q0']))==float(z['q0'])
    assert len(base)==16
    assert not any(all(sum(int(r['robust']) for r in ph if r['arm']==m and r['task']==k)>=6 for k in ['0','1']) for m in ['pause','back'])
    fixed(out/'plan.csv',plan())
    fs=['horizon/'+f for f in ('reopen_eval.py','reopen_common.py','reopen_protocol.md','reopen_inputs.sha256','reopen/physical.csv','reopen/starts.csv','reopen/plan.csv','start_reopen.sh','after_cancel.sh','draw_check.py','decode_audit.py','verify.py','expand.py')]
    fs+=['native/'+f for f in ('policy.py','launch.sh','pilot.py','model/config.json')]+['teacher/collect.py']
    fixed(out/'sources.csv',[dict(path=p,sha256=sha(Path(p))) for p in fs])
    print('verified plan',sha(out/'plan.csv'),sha(out/'sources.csv'))
def inspect(r,audit=False):
    f=dest(r,r['arm'])
    with np.load(f,allow_pickle=False) as z:
        assert all(str(z[k])==v for k,v in r.items()) and float(z['q0'])==base[r['seed']]
        assert np.array_equal(z['prompt'],[token[r['request']]]) and np.array_equal(noise(r),z['u'])
        assert len(z['states'])==len(z['imagesha'])==160 and np.isfinite(z['states']).all()
        sc=score(int(r['task']),z['b'],z['q'])
        record=dict(**r,q0=float(z['q0']),image=str(z['imagesha'][0]),**sc,sha256=sha(f))
        if not audit:return record
        return record,dict(seed=r['seed'],arm=r['arm'],sha256=record['sha256'],cmd_error=commands(z['ids'],z['actions']),
                  **draws(z['logits'],z['ids'],z['u'],z['stats'],True))
def run():
    assert os.environ['CUDA_VISIBLE_DEVICES']==uuid
    from collect import OffScreenRenderEnv,reset,Native,image,file
    table=out/'episodes.csv';rows=read(table) if table.exists() else []
    assert len(rows)%8==0 and len(rows)<=48
    expected={dest(r,r['arm']) for r in rows+read(out/'physical.csv')}
    assert expected==set((out/'raw').iterdir())
    for r,a in zip(rows,plan()):assert r=={k:str(x) for k,x in inspect(a).items()}
    pi=Native()
    for off in range(len(rows),48,8):
        batch=plan()[off:off+8];arm=batch[0]['arm'];k=int(batch[0]['task'])
        es=[];obs=[];hist=[[] for _ in batch];start=time.monotonic()
        pi.ids=pi.prompt(batch[0]['request']);u=np.stack([noise(r) for r in batch])
        try:
            for r in batch:
                e=OffScreenRenderEnv(bddl_file_name=str(bddl(file.parent,k)),camera_names=['agentview'],camera_widths=256,camera_heights=256,hard_reset=True)
                es.append(e);o,_,q=prefix(e,r,reset);assert q==base[r['seed']]
                obs.append(o)
            print('prefix verified',off,arm,k,flush=True)
            for i in range(160):
                imgs=[image(o) for o in obs];a,ids,h,l,_=pi.act(imgs,u[:,i])
                for j,e in enumerate(es):
                    s=e.get_sim_state().copy();obs[j],*_=e.step(a[j].tolist());b,q=metric(e,k)
                    hist[j].append((s,hashlib.sha256(imgs[j].tobytes()).hexdigest(),a[j],ids[j],h[j],l[j],b,q))
                if i%40==0:print('reopen',off,arm,i,round(time.monotonic()-start,2),flush=True)
            for j,r in enumerate(batch):
                f=dest(r,arm);tmp=f.with_suffix('.part.npz');assert not f.exists() and not tmp.exists()
                d={key:np.stack(z) for key,z in zip('states imagesha actions ids stats logits b q'.split(),zip(*hist[j]))}
                np.savez(tmp,**r,**d,q0=base[r['seed']],prompt=pi.ids.cpu().numpy(),u=u[j]);tmp.replace(f)
                rec=inspect(r)
                for prev in rows:
                    if prev['seed']==r['seed']:assert rec['image']==prev['image']
                rows.append(rec)
            save(table,rows);print('committed',len(rows),flush=True)
        finally:
            for e in es:e.close()
def audit(partial):
    rows=read(out/'episodes.csv');n=len(rows);seen={};checks=[]
    assert n%8==0 and 0<n<=48 and (partial or n==48)
    for row,r in zip(rows,plan()):
        a,b=inspect(r,True)
        assert {k:str(x) for k,x in a.items()}==row
        assert seen.setdefault(r['seed'],row['image'])==row['image']
        checks.append(b)
    assert len(set(seen.values()))==len(seen)
    fixed(out/f'checked_{n}.csv',checks)
    if partial:print('verified partial',n);return
    ph=read(out/'physical.csv');y={(r['seed'],r['arm']):r for r in rows+ph}
    assert len(y)==80 and set((out/'raw').iterdir())=={dest(r,r['arm']) for r in rows+ph}
    summary=[];pairs=[];metrics=['restore','robust','keep_in','never','early','end_in','open_end','ever_closed']
    for g in ('all','0','1'):
        ss=[r['seed'] for r in inputs() if g in ('all',r['task'])]
        for m in arms+['pause','back']:
            summary.append(dict(group=g,arm=m,n=len(ss),**{a:sum(int(y[s,m][a]) for s in ss) for a in metrics}))
        for a in metrics:
            for m,l in [('open','old'),('keep','open'),('open','pause'),('open','back'),('keep','old')]:
                v=[int(y[s,m][a])-int(y[s,l][a]) for s in ss];d=len(ss)-v.count(0)
                p=sum(math.comb(d,i) for i in range(d+1) if abs(2*i-d)>=abs(sum(v)))/(2**d)
                pairs.append(dict(group=g,contrast=m+'-'+l,metric=a,n=len(ss),delta=sum(v)/len(ss),wins=v.count(1),losses=v.count(-1),ties=v.count(0),p=p))
    fixed(out/'summary.csv',summary);fixed(out/'pairs.csv',pairs)
    print('verified reopen',n,sha(out/'episodes.csv'),flush=True)
if __name__=='__main__':
    prepare()
    if sys.argv[1:]==['--run']:run()
    elif sys.argv[1]=='--audit':audit('--partial' in sys.argv)
    else:assert sys.argv[1:]==['--prepare']
