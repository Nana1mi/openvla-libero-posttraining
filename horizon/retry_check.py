"""Independent CPU validation. Reads the outcomes only at the completed endpoint."""
import csv,sys,math,hashlib,itertools
from pathlib import Path
d=Path(__file__).resolve().parent/'retry'
def read(f):
    with (d/(f+'.csv')).open(encoding='utf8',newline='') as h:return list(csv.DictReader(h))
def check():
    s=read('selection');cal=[r for r in s if r['side']=='cal']
    a=['fresh','retry','shuffle','repeat'];names=['base']+a
    al=read('allocation');sc=read('screen')
    assert len(al)==256 and len(sc)==16 and len(cal)==len({r['seed'] for r in cal})==12
    assert not {r['seed'] for r in al}&{r['seed'] for r in cal}
    for k in '0123':
        first=[];other=[];masks=[]
        for arm in a:
            take=lambda z:[r for r in z if r['task']==k and r['arm']==arm]
            batch=take(al);stat,=take(sc);g=batch[:8];h=batch[8:]
            assert len(batch)==len({r['file'] for r in batch})==16 and len({r['seed'] for r in g})==8
            if not first:first=[r['file'] for r in g];other=[r['file'] for r in h]
            assert first==[r['file'] for r in g] and all(r['rep']=='0' for r in g)
            mask=[int(r['rep']) for r in h];masks.append(mask)
            assert all((u['initial']==v['initial'] and v['rep']=='1') if b else (v['file']==o and u['initial']!=v['initial']) for u,v,b,o in zip(g,h,mask,other))
            pos=[r for r in batch if r['ok']=='1']
            fit=[r for r in s if r['side']==arm and r['task']==k]
            assert sorted(r['file'] for r in fit)==sorted(r['file'] for r in pos)
            assert sum(int(r['frames_used']) for r in fit)==48
            assert int(stat['steps'])==sum(int(r['n']) for r in batch)
            assert int(stat['success'])==len(pos)==int(stat['covered'])+int(stat['repeated'])
            assert len({r['seed'] for r in pos})==int(stat['covered'])
            assert int(stat['rescued'])==sum(int(v['ok']) for u,v in zip(g,h) if u['ok']=='0' and u['seed']==v['seed'])
        assert masks[0]==[0]*8 and masks[3]==[1]*8 and sum(masks[1])==sum(masks[2])
        assert masks[1]==[1-int(r['ok']) for r in g]
    plan=read('eval/plan')
    assert len(plan)==240 and len({r['seed'] for r in plan})==48
    assert not {r['seed'] for r in plan}&{r['seed'] for r in s}
    assert all(r['arm']==names[(i//12)%5] and int(r['noise'])==100*int(r['seed'])+93 for i,r in enumerate(plan))
    if sys.argv[1:]==['--plan']:print('verified 256 assignments, 12 calibration, 240 planned');return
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
        assert len({(e['task_index'],e['slot']) for e in sub})==48
        for j,e in enumerate(sub):
            assert e['arm']==r['arm'] and int(e['step'])==j+1
            assert all(e[k]==u[j][k] for k in ['task','slot','task_index'])
            assert all(0<float(e[k])<math.inf for k in ['nll','norm'])
    print('verified four matched fits')
    if sys.argv[1:]==['--fit']:return
    ep=read('eval/episodes');ck=read('eval/checked_240')
    assert len(ep)==len(ck)==240
    for n in [60,120,180]:assert read('eval/checked_'+str(n))==ck[:n]
    initial={}
    for p,r,t in zip(plan,ep,ck):
        assert all(r[k]==p[k] for k in p) and all(r[k]==t[k] for k in ['seed','arm','sha256'])
        assert initial.setdefault(r['seed'],(r['initial'],r['image']))==(r['initial'],r['image'])
        assert int(t['tokens'])==7*int(r['n']) and float(t['gap'])<2e-6 and float(t['cmd_error'])<1e-8
        assert int(r['ok']) or int(r['n'])==520
    assert len(set(initial.values()))==48
    summary=read('eval/summary');pairs=read('eval/pairs')
    assert len(summary)==25 and len(pairs)==50
    for g in ['all','0','1','2','3']:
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
    print('verified retry endpoint',sum(int(r['n']) for r in ep),sum(int(r['boundary']) for r in ck))
if __name__=='__main__':check()
