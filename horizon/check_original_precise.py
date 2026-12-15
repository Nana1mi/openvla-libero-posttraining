"""Raw Research host audit companion: verify source hashes, routing, treatment, paired tests. Standard library only."""
from pathlib import Path
import hashlib,sys,csv,math,itertools,statistics
d=Path('outputs/horizon');pool=d/'original_pool';tr=d/'original_teacher';fit=d/'original_fit';ev=d/'original_eval'
def tab(p):return list(csv.DictReader(p.open(encoding='utf8')))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def sampling(n):
    file=pool/('episodes.csv' if n==32 else f'episodes_{n}.csv')
    rows=tab(file);checks=tab(pool/f'checked_{n}.csv');plan=tab(pool/'train.csv');hold=tab(pool/'hold.csv')
    assert len(rows)==len(checks)==n and len(plan)==len(hold)==32 and n in (8,16,24,32)
    assert len({r['seed'] for r in plan+hold})==36 and len({r['noise'] for r in plan+hold})==64
    for r in tab(pool/'source.csv'):
        if r['path'].startswith('horizon/'):assert sha(Path('outputs')/r['path'])==r['sha256']
    for j in range(8,n,8):
        prev=pool/f'episodes_{j}.csv'
        if prev.exists():assert tab(prev)==rows[:j] and tab(pool/f'checked_{j}.csv')==checks[:j]
    sig={};counts=[];out=[]
    for r,t,c in zip(rows,plan,checks):
        assert all(r[k]==t[k] for k in ('seed','task','rep')) and all(r[k]==c[k] for k in ('seed','rep','ok','n'))
        assert int(r['frames'])==int(r['n'])<=520 and int(c['tokens'])==7*int(r['n'])
        assert r['ok']=='1' or r['n']=='520'
        assert float(c['cmd_error'])<1.e-8 and int(c['grip_miss'])==0 and float(c['max_cdf_gap'])<2.e-6
        assert sig.setdefault(r['seed'],r['initial'])==r['initial']
    assert len(sig)==len(set(sig.values()))==n//8
    for i in range(0,n,8):
        a=rows[i:i+8];y=[int(r['ok']) for r in a];counts.append(sum(y))
        for j,r in enumerate(a):
            adv=(y[j]-statistics.mean(y))/(statistics.stdev(y)+1.e-6)
            sib=next((u for u in range(8) if y[u] and j!=u),-1)
            out.append(dict(seed=r['seed'],rep=j,adv=adv,ok=y[j],sibling=sib,sdpo=int(not y[j] and sib>=0),available=int(sib>=0),
                       fallback=int(not y[j] and sib<0),teacher=a[sib]['sha256'] if sib>=0 else '',student=r['sha256'],n=int(r['n'])))
    stats=dict(episodes=n,sha256=sha(file),success=counts,steps=sum(r['n'] for r in out),tokens=sum(r['n']*7 for r in out),reset=10*n,
       sdpo=sum(r['sdpo'] for r in out),sdpo_tokens=sum(r['n']*7*r['sdpo'] for r in out),available=sum(r['available'] for r in out),
       fallback=sum(r['fallback'] for r in out),zero_adv=sum(r['adv']==0 for r in out))
    print(stats)
    return stats,out
def teacher():
    _,ref=sampling(32);routes=tab(tr/'routes.csv');cache=tab(tr/'cache.csv')
    assert len(routes)==32 and len(cache)==sum(r['available'] for r in ref)
    for r,v in zip(routes,ref):
        for k,x in v.items():
            if k=='adv':assert abs(float(r[k])-x)<1.e-10
            else:assert r[k]==str(x)
        assert int(r['sub0'])+int(r['sub1'])==int(r['n'])*v['available']
    for r,v in zip(cache,[x for x in ref if x['available']]):
        assert all(r[k]==str(v[k]) for k in ('seed','rep','sdpo')) and int(r['frames'])==v['n']
    print('teacher totals and SRPO subset',[(sum(float(r['seconds']) for r in subset),sum(int(r['frames']) for r in subset)) for subset in (cache,[r for r in cache if int(r['sdpo'])])])
    return ref
def training():
    ref=teacher();updates=tab(fit/'updates.csv');assert [r['arm'] for r in updates]==['sft','grpo','sdpo','route','srpo']
    for r in updates:
        a=r['arm'];f=fit/(a+'_trace.csv');assert sha(f)==r['trace'] and sha(fit/(a+'.pt'))==r['sha256']
        trace=tab(f);assert len(trace)==10
        for i,t in enumerate(trace,1):
            assert int(t['step'])==i and abs(float(t['lr'])-5.e-7*i)<1.e-14
            def mass(k):return sum(b['n']*7*b[k] for b in ref)
            n=sum(b['n']*7 for b in ref)
            s=mass('ok') if a=='sft' else 0
            d=mass('available') if a=='sdpo' else mass('sdpo') if a in ('srpo','route') else 0
            g=n-d if a in ('srpo','route','grpo') else 0
            assert [int(t[k]) for k in ('tokens','sft','grpo','sdpo','den')]==[n,s,g,d,s+g+d]
            if d:assert abs(float(t['weight_mean'])-1.)<2e-6 and 0<float(t['ess'])<=d*1.00001
            assert math.isfinite(float(t['kl'])) and 0<=float(t['delta'])
        assert abs(float(r['kl'])-float(trace[-1]['kl']))<1.e-7
    print('training verified')
def precision(n):
    assert n in (144,192)
    rows=tab(ev/('episodes.csv' if n==192 else 'episodes_144.csv'))
    audit=tab(ev/f'checked_{n}.csv')
    flag=tab(ev/f'grip_{n}.csv')
    assert len(rows)==len(audit)==len(flag)==n
    assert rows[:24]==tab(ev/'episodes_24.csv') and audit[:24]==tab(ev/'checked_24.csv')
    assert rows[:144]==tab(ev/'episodes_144.csv') and audit[:144]==tab(ev/'checked_144.csv') and flag[:144]==tab(ev/'grip_144.csv')
    wanted={}
    for i,(r,c,g) in enumerate(zip(rows,audit,flag)):
        assert int(g['row'])==i and r['sha256']==c['sha256']==g['sha256']
        assert int(g['steps'])==int(r['n']) and int(g['inconsistent'])==0
        m=set(map(int,g['miss_times'].split()));a=set(map(int,g['ambiguous_times'].split()))
        assert len(m)==int(g['token_miss'])==int(c['grip_miss']) and len(a)==int(g['uncertain'])
        assert int(g['physical_miss'])<=len(a&m)
        for j in sorted(a|m):
            assert 0<=j<int(r['n'])
            wanted[i,j]=r
    print('flag totals',n,[sum(int(g[k]) for g in flag) for k in ('steps','token_miss','physical_miss','uncertain','inconsistent')],len(wanted))
    if n==144:
        assert len(wanted)==14
        return
    root=d/'original_precision'
    plan=tab(root/'plan.csv');proof=tab(root/'verified.csv')
    assert len(wanted)==len(plan)==len(proof)
    for (i,j),p,v in zip(wanted,plan,proof):
        assert all(v[k]==p[k] for k in p)
        assert (int(v['row']),int(v['t']))==(i,j)
        assert all(v[k]==wanted[i,j][k] for k in ('task','arm','seed','sha256'))
        assert v['file']==f'{i}_{j}.npz' and sha(root/v['file'])==v['proof']
        assert int(v['cmd'])==(-1 if int(v['id7'])<65 else 1)
        assert (int(v['cmd'])==-1)==(float(v['u'])<=float(v['cdf64']))
        assert float(v['stats_error'])<1e-4
    log=(d/'original_precision01.log').read_text(encoding='utf8')
    assert 'verified original_precision' in log and 'queue_precision exit=0' in log
    print('precision replay verified',len(wanted))
def evaluation():
    precision(192)
    rows=tab(ev/'episodes.csv');checks=tab(ev/'checked_192.csv');plan=tab(ev/'plan.csv')
    assert len(rows)==len(plan)==len(checks)==192
    v={};st={}
    for r,t,c in zip(rows,plan,checks):
        assert all(r[k]==x for k,x in t.items()) and c['sha256']==r['sha256']
        assert int(c['tokens'])==int(r['n'])*7 and float(c['cmd_error'])<1e-8 and float(c['max_cdf_gap'])<2e-6
        assert st.setdefault(r['seed'],r['initial'])==r['initial']
        v[r['seed'],r['arm']]=int(r['ok'])
    assert len(v)==192 and len(st)==len(set(st.values()))==32
    def seeds(g):return sorted({r['seed'] for r in rows if g in ('all',r['task'])})
    su=tab(ev/'summary.csv');pairs=tab(ev/'pairs.csv');assert len(su)==30 and len(pairs)==75
    for r in su:
        assert sum(v[s,r['arm']] for s in seeds(r['group']))==int(r['success'])
    net={}
    for r in pairs:
        a,b=r['contrast'].split('-');g=r['group'];z=[v[s,a]-v[s,b] for s in seeds(g)]
        m=len(z)-z.count(0);p=min(1,2*sum(math.comb(m,j) for j in range(min(z.count(-1),z.count(1))+1))/2**m)
        assert (z.count(1),z.count(-1),z.count(0))==tuple(int(r[k]) for k in ('wins','losses','ties'))
        assert float(r['delta'])==sum(z)/len(z) and float(r['p'])==p
        net[g,r['contrast']]=sum(z)
    assert len(net)==75
    print('paired deltas',[(k,net['all','srpo-'+k]) for k in ('base','sft','grpo','sdpo','route')])
    print('advance',net['all','srpo-grpo']>=4 and min(net['all','srpo-sft'],net['all','srpo-sdpo'])>0 and sum(net[k,'srpo-grpo']>0 for k in '0123')>=2)
if __name__=='__main__':
    arg=sys.argv[1]
    if arg=='blind':precision(144)
    elif arg.isdigit():sampling(int(arg))
    else:{'teacher':teacher,'fit':training,'eval':evaluation}[arg]()
