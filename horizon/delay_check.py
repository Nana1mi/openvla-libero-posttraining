"""Independent CPU validation. Reads the outcomes only at the completed endpoint."""
import csv,sys,math,hashlib,itertools
from pathlib import Path
d=Path(__file__).resolve().parent/'delay'
def read(f):
    with (d/(f+'.csv')).open(encoding='utf8',newline='') as h:return list(csv.DictReader(h))
def check():
    s=read('selection');cal=[r for r in s if r['side']=='cal']
    assert len(s)==44 and len(cal)==12
    assert len({r['seed'] for r in s})==28
    for i in range(16):
        a,b=s[2*i:2*i+2];assert a['initial']==b['initial'] and a['seed']==b['seed']
        assert a['ok']==b['ok']=='1' and 0<int(a['first'])<=192<int(b['first'])
        assert a['pair']==b['pair']==str(i) and a['parity']!=b['parity'] and a['rand']!=b['rand']
    assert sum(int(r['rand']) for r in s[:32:2])==8
    a=['early','late','random','both'];names=['base']+a
    plan=read('eval/plan')
    assert len(plan)==180 and len({r['seed'] for r in plan})==36
    assert not {r['seed'] for r in plan}&{r['seed'] for r in s}
    assert all(r['arm']==names[(i//12)%5] and int(r['noise'])==100*int(r['seed'])+93 for i,r in enumerate(plan))
    if sys.argv[1:]==['--plan']:print('verified 16 pairs, 12 calibration, 180 planned');return
    fits=read('fits');u=read('updates');c=read('cross')
    assert [r['arm'] for r in fits]==a and len({r['target'] for r in fits})==1
    assert len(u)==192 and len(c)==len({(r['arm'],r['source']) for r in c})==16
    for i,r in enumerate(fits):
        assert int(r['params'])==131072 and int(r['frames'])==192 and int(r['steps'])==48
        assert 0<float(r['scale'])<=1 and abs(float(r['cal_kl'])/float(r['target'])-1)<=.2
        assert all(math.isfinite(float(r[k])) and float(r[k])>0 for k in ['raw_parameter_delta','effective_matrix_norm','raw_kl'])
        f=d/(r['arm']+'.pt')
        if f.exists():assert hashlib.sha256(f.read_bytes()).hexdigest()==r['sha256']
        elif d.parent.name=='horizon':raise AssertionError(f)
        sub=u[i*48:i*48+48]
        assert len({(e['pair'],e['slot']) for e in sub})==48
        for j,e in enumerate(sub):
            assert e['arm']==r['arm'] and int(e['step'])==j+1
            assert all(e[k]==u[j][k] for k in ['task','slot','pair'])
            assert all(0<float(e[k])<math.inf for k in ['nll','norm'])
    print('verified four matched fits')
    if sys.argv[1:]==['--fit']:return
    ep=read('eval/episodes');ck=read('eval/checked_180')
    assert len(ep)==len(ck)==180
    for n in [60,120]:assert read('eval/checked_'+str(n))==ck[:n]
    initial={}
    for p,r,t in zip(plan,ep,ck):
        assert all(r[k]==p[k] for k in p) and all(r[k]==t[k] for k in ['seed','arm','sha256'])
        assert initial.setdefault(r['seed'],(r['initial'],r['image']))==(r['initial'],r['image'])
        assert int(t['tokens'])==7*int(r['n']) and float(t['gap'])<2e-6 and float(t['cmd_error'])<1e-8
        assert int(r['ok']) or int(r['n'])==520
    assert len(set(initial.values()))==36
    summary=read('eval/summary');pairs=read('eval/pairs')
    assert len(summary)==20 and len(pairs)==40
    for g in ['all','0','1','3']:
        v=[r for r in ep if g in ('all',r['task'])]
        wins={a:{r['seed']:int(r['ok']) for r in v if r['arm']==a} for a in names}
        for a in names:
            t,=[r for r in summary if r['group']==g and r['arm']==a]
            assert len(wins[a])==int(t['n']) and int(t['success'])==sum(wins[a].values())
            assert int(t['steps'])==sum(int(r['n']) for r in v if r['arm']==a)
        for x,y in itertools.combinations(names,2):
            t,=[r for r in pairs if r['group']==g and r['contrast']==y+'-'+x]
            z=[wins[y][s]-b for s,b in wins[x].items()]
            w=z.count(1);l=z.count(-1)
            assert [int(t[k]) for k in ['wins','losses','ties']]==[w,l,z.count(0)]
            p=min(1,2*sum(math.comb(w+l,j) for j in range(min(w,l)+1))/2**(w+l))
            assert abs(p-float(t['p']))<1e-12 and abs(sum(z)/len(z)-float(t['delta']))<1e-12
    print('verified delay endpoint',sum(int(r['n']) for r in ep),sum(int(r['boundary']) for r in ck))
if __name__=='__main__':check()
