"""Independently verify refreshed inputs, group routing and token budgets. Standard library only."""
from pathlib import Path
import math,sys,csv,statistics,hashlib
d=Path(__file__).resolve().parent
root=d/'online2'
names=['sft','grpo','sdpo','route','srpo']
def tab(f):
    with f.open(encoding='utf8') as g:return list(csv.DictReader(g))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(f,a):
    if f.exists():
        assert tab(f)==[{k:str(v) for k,v in z.items()} for z in a]
        return
    with f.open('x',newline='',encoding='utf8') as g:
        w=csv.DictWriter(g,fieldnames=list(a[0]),lineterminator='\n')
        w.writeheader();w.writerows(a)
def audit(counts,fit=False):
    assert len(counts)==5 and all(n in (0,8,16,24,32) for n in counts)
    if fit:assert counts==[32]*5
    tr=tab(root/'train.csv');held=tab(root/'hold.csv')
    old=tab(d/'original_pool/train.csv')+tab(d/'original_pool/hold.csv')
    assert len(tr)==len(held)==32 and len({x['noise'] for x in tr+held+old})==128
    assert len({x['seed'] for x in tr+held+old})==72
    ref={};out=[];details=[];fitted=[]
    oldinit={r['initial'] for p in ('original_eval','original_pool') for r in tab(d/p/'episodes.csv')}
    for arm,n in zip(names,counts):
        if not n:continue
        base=root/arm;folder=base/'pool';suffix='' if n==32 else '_'+str(n)
        ep=tab(folder/('episodes'+suffix+'.csv'));ck=tab(folder/f'checked_{n}.csv')
        assert len(ep)==len(ck)==n and tab(folder/'train.csv')==tr
        for src in tab(folder/'source.csv'):
            if src['path'].startswith('horizon/'):
                assert sha(d/src['path'][8:])==src['sha256'],src
        for m in range(8,n,8):
            if (folder/f'episodes_{m}.csv').exists():
                assert tab(folder/f'episodes_{m}.csv')==ep[:m] and tab(folder/f'checked_{m}.csv')==ck[:m]
        rows=[]
        for j in range(0,n,8):
            gr=ep[j:j+8];ys=[int(x['ok']) for x in gr]
            assert set(ys)<={0,1}
            for i,x in enumerate(gr):
                c=ck[j+i];plan=tr[j+i]
                assert (x['task'],x['seed'],x['rep'])==(plan['task'],plan['seed'],str(i))
                assert plan['rep']==x['rep'] and int(plan['noise'])==int(x['seed'])*100+i
                assert x['initial']==ref.setdefault(x['seed'],x['initial']) and x['initial'] not in oldinit
                assert all(x[k]==c[k] for k in ('n','ok','seed','rep'))
                assert float(c['cmd_error'])<1e-8 and float(c['gap'])<2e-6 and float(c['max_reconstruction'])<5e-5
                assert max(float(c['h_err']),float(c['lp_err']))<1e-5
                assert int(c['tokens'])==7*int(x['n']) and (ys[i] or int(x['n'])==520)
                sib=next((l for l,t in enumerate(ys) if t and l!=i),-1)
                avail=sib>=0
                adv=(ys[i]-statistics.mean(ys))/(statistics.stdev(ys)+1e-6)
                dist=avail and not ys[i]
                use_teacher=(arm=='sdpo' and avail) or (arm in ('route','srpo') and dist)
                pg=arm=='grpo' or (arm in ('route','srpo') and not dist)
                rows.append(dict(i=j+i,ok=ys[i],task=x['task'],seed=x['seed'],rep=x['rep'],nt=int(c['tokens']),
                    adv=adv,sib=sib,available=int(avail),fail_sdpo=int(dist),fallback=int(not avail and not ys[i]),
                    teacher=int(use_teacher),pg=int(pg),sft=int(arm=='sft' and ys[i]),
                    student=x['sha256'],teacher_hash=gr[sib]['sha256'] if avail else ''))
        def summary(a,g):
            def tokens(pred):return sum(r['nt'] for r in a if pred(r))
            y=dict(arm=arm,group=g,n=len(a),success=sum(r['ok'] for r in a),
                mixed=len({r['seed'] for r in a if r['adv']!=0}),steps=sum(r['nt'] for r in a)//7,
                with_sibling=sum(r['available'] for r in a),failure_with_sibling=sum(r['fail_sdpo'] for r in a),
                failure_without_sibling=sum(r['fallback'] for r in a),teacher_episodes=sum(r['teacher'] for r in a),
                tokens=sum(r['nt'] for r in a),sft=tokens(lambda r:r['sft']),sdpo=tokens(lambda r:r['teacher']),
                grpo=tokens(lambda r:r['pg']),pg_positive=tokens(lambda r:r['pg'] and r['adv']>0),
                pg_negative=tokens(lambda r:r['pg'] and r['adv']<0),pg_zero=tokens(lambda r:r['pg'] and r['adv']==0))
            assert y['grpo']==y['pg_positive']+y['pg_negative']+y['pg_zero']
            y['den']=y['sft']+y['sdpo']+y['grpo']
            return y
        rec=summary(rows,'all');out.append(rec)
        for t in range(n//8):details.append(summary(rows[8*t:8*t+8],str(t)))
        if not fit:continue
        routes=tab(base/'teacher/routes.csv');cache=tab(base/'teacher/cache.csv')
        assert len(routes)==32 and len(cache)==rec['teacher_episodes']
        for a,b in zip(rows,routes):
            assert abs(float(b['adv'])-a['adv'])<1e-10
            assert all(str(a[k])==b[k] for k in ('ok','task','seed','rep','student','available','fallback'))
            assert (a['sib'],a['fail_sdpo'],a['teacher_hash'])==(int(b['sibling']),int(b['sdpo']),b['teacher'])
        for a,b in zip([r for r in rows if r['teacher']],cache):
            assert (a['seed'],a['rep'],a['nt'])==(b['seed'],b['rep'],7*int(b['frames']))
        f=base/'fit';info,=tab(f/'updates.csv');trace=tab(f/'trace.csv')
        assert len(trace)==10 and info['arm']==arm and sha(f/'trace.csv')==info['trace']
        assert sha(f/(arm+'.pt'))==info['sha256']
        for i,t in enumerate(trace,11):
            assert int(t['step'])==i and float(t['lr'])==5e-6
            assert all(int(t[k])==rec[k] for k in ('tokens','sft','sdpo','grpo','den'))
            assert all(math.isfinite(float(t[k])) for k in ('kl','kl_behavior','update_norm','delta'))
            if rec['sdpo']:assert abs(float(t['weight_mean'])-1)<2e-6 and 0<float(t['ess'])<=rec['sdpo']+1e-3
        assert int(info['actual_step'])==10+sum(int(r['updated']) for r in trace)
        fitted.append(dict(**rec,teacher_seconds=sum(float(r['seconds']) for r in cache),fit_seconds=info['seconds'],
                           **{k:info[k] for k in ('actual_step','kl','kl_behavior','delta','update_norm','H','ess')}))
    assert len(set(ref.values()))==len(ref)==max(counts)//8
    total=sum(counts)
    save(root/f'coverage_{total}.csv',out+details)
    if fitted:save(root/'update_audit.csv',fitted)
    print('verified training records',total,'steps',sum(r['steps'] for r in out))
    for r in out:print(r)
if __name__=='__main__':
    if sys.argv[1:]==['--fit']:audit([32]*5,True)
    else:audit(list(map(int,sys.argv[1:])))
