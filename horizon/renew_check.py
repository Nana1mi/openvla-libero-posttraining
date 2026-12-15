"""Independent preflight, dataset, adapter and held-out checks. No held-out scoring before 72."""
from pathlib import Path
import csv,sys,math,itertools,hashlib
d=Path(__file__).resolve().parent/'renew'
def read(f):
    with (d/(f+'.csv')).open(encoding='utf8',newline='') as h:return list(csv.DictReader(h))
def fixed(f,rows):
    p=d/(f+'.csv')
    if not p.exists():
        with p.open('x',encoding='utf8',newline='') as h:
            w=csv.DictWriter(h,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    assert read(f)==[{k:str(v) for k,v in r.items()} for r in rows]
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def test():
    names=['base','old','fresh']
    train=read('plan');held=read('eval/plan');parent,=read('parent')
    assert parent==next(r for r in read('../retry/fits') if r['arm']=='fresh')
    assert digest(d.parent/'retry/fresh.pt')==parent['sha256']
    assert len(train)==64 and len(held)==72
    assert len({r['seed'] for r in train+held})==88
    for i,r in enumerate(train):
        k=i//16;s=171100+100*k+i%16
        assert int(r['seed'])==s and int(r['task'])==k and int(r['noise'])==100*s and r['rep']=='0'
    for i,r in enumerate(held):
        s=172400+i%24
        assert int(r['seed'])==s and r['task']=='3' and r['arm']==names[i//24] and int(r['noise'])==100*s+93
    if sys.argv[1:]==['--plan']:print('verified plan 64 + 72');return
    g=read('episodes');ck=read('checked');screen=read('screen')
    assert len(g)==len(ck)==len({r['initial'] for r in g})==64 and len(screen)==4
    for p,r,c in zip(train,g,ck):
        assert all(r[k]==p[k] for k in ['seed','task','rep']) and r['sha256']==c['sha256'] and c['seed']==r['seed']
        assert int(c['tokens'])==int(r['n'])*7 and float(c['gap'])<2e-6 and float(c['cmd_error'])<1e-8
        assert r['ok']=='1' or int(r['n'])==520
    for k,b in enumerate(screen):
        sub=[r for r in g if r['task']==str(k)]
        assert int(b['task'])==k and int(b['success'])==sum(int(r['ok']) for r in sub)
        assert int(b['steps'])==sum(int(r['n']) for r in sub)
    if min(int(b['success']) for b in screen)==0:
        assert not (d/'selection.csv').exists() and sys.argv[1:]==['--pool']
        print('verified 64, no complete support');return
    s=read('selection');cal=[r for r in s if r['side']=='cal'];pos=[r for r in s if r['side']=='fresh']
    assert len(s)==len(cal)+len(pos) and len(cal)==12
    assert cal==[r for r in read('../retry/selection') if r['side']=='cal']
    assert not {r['initial'] for r in g}&{r['initial'] for r in cal}
    assert sorted(r['sha256'] for r in pos)==sorted(r['sha256'] for r in g if r['ok']=='1')
    for k in '0123':
        z=[int(r['frames_used']) for r in pos if r['task']==k]
        assert sum(z)==48 and max(z)-min(z)<=1
    print('verified independent collection and selected frames')
    if sys.argv[1:]==['--pool']:return
    fit,=read('fits');u=read('updates');c,=read('cross')
    assert fit['arm']==c['arm']==c['source']=='fresh'
    assert digest(d/'fresh.pt')==fit['sha256']!=parent['sha256']
    assert all(fit[k]==parent[k] for k in ['init_seed','order_seed','params','frames','steps'])
    assert len(u)==48 and len({(r['task_index'],r['slot']) for r in u})==48
    assert abs(float(fit['target'])-min(float(parent['cal_kl']),float(fit['raw_kl'])))<1e-8
    assert abs(float(fit['cal_kl'])/float(fit['target'])-1)<=.2 and 0<float(fit['scale'])<=1
    assert all(0<float(fit[k])<math.inf for k in ['raw_parameter_delta','effective_matrix_norm'])
    for i,(r,o) in enumerate(zip(u,read('../retry/updates')[:48])):
        assert r['arm']=='fresh' and int(r['step'])==i+1 and 0<float(r['norm'])<math.inf and 0<float(r['nll'])<math.inf
        assert all(r[k]==o[k] for k in ['task','task_index','slot','step'])
    print('verified new weights and archived parent')
    if sys.argv[1:]==['--fit']:return
    ep=read('eval/episodes');checked=read('eval/checked_72')
    assert len(ep)==len(checked)==72
    starts={};ix={}
    for p,r,b in zip(held,ep,checked):
        assert all(r[k]==v for k,v in p.items()) and all(r[k]==b[k] for k in ['seed','arm','sha256'])
        assert int(r['n'])*7==int(b['tokens']) and float(b['cmd_error'])<1e-8 and float(b['gap'])<2e-6
        assert starts.setdefault(r['seed'],(r['initial'],r['image']))==(r['initial'],r['image'])
        ix[r['arm'],r['seed']]=int(r['ok'])
    assert len(set(starts.values()))==24 and not {p[0] for p in starts.values()}&{r['initial'] for r in g+cal}
    pairs=read('eval/pairs');summary=read('eval/summary')
    assert len(pairs)==len(summary)==3
    counts={};ret=[];delta={};prob={}
    for a in names:
        q,=[r for r in summary if r['arm']==a]
        counts[a]=sum(ix[a,s] for s in starts)
        assert counts[a]==int(q['success']) and int(q['n'])==24 and int(q['steps'])==sum(int(r['n']) for r in ep if r['arm']==a)
        count=lambda y,z:sum(ix['base',s]==y and ix[a,s]==z for s in starts)
        ret.append(dict(arm=a,kept=count(1,1),lost=count(1,0),added=count(0,1),missed=count(0,0)))
    fixed('eval/retention',ret)
    for a,b in itertools.combinations(names,2):
        key=b+'-'+a;v=[ix[b,s]-ix[a,s] for s in starts];w=v.count(1);l=v.count(-1)
        prob[key]=min(1.,2*sum(math.comb(w+l,i) for i in range(min(w,l)+1))/2**(w+l));delta[key]=w-l
        p,=[r for r in pairs if r['contrast']==key]
        assert [int(p[k]) for k in ['wins','losses','ties']]==[w,l,v.count(0)] and abs(float(p['p'])-prob[key])<1e-12
    passed=delta['fresh-base']>=5 and prob['fresh-base']<=.1 and delta['old-base']>0
    print('verified renew endpoint',counts,'primary p',prob['fresh-base'],'advance',passed)
if __name__=='__main__':test()
