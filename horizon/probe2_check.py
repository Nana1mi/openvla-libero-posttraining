"""Rebuild the paired probe2 contrasts from the final exported tables, no GPU."""
from pathlib import Path
import csv, hashlib, sys
base=Path(__file__).resolve().parent
def read(name):
    with (base/name).open(encoding='utf8',newline='') as f:
        return list(csv.DictReader(f))
def table(name):return read('probe2/'+name+'.csv')
def start(r):return (r['seed'],r['rep'])
def same(a,b):return all(a[k]==b[k] for k in a)
def check():
    source=table('source')
    assert len({r['file'] for r in source})==len(source)==13
    for r in source:
        p=base/r['file'].removeprefix('horizon/')
        if p.suffix=='.pt' and not p.exists():
            row,= [x for x in read(str((p.parent/'updates.csv').relative_to(base))) if x['path']==r['file']]
            assert row['sha256']==r['sha256']
        else:assert hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256'],p
    routes=read('online2/srpo/teacher/routes.csv')
    train=read('online2/srpo/pool/episodes.csv')
    assert len(routes)==len(train)==32
    pool={start(r):r for r in train}
    fail={start(r):r for r in routes if r['ok']=='0'}
    plan=table('plan')
    assert len(plan)==78 and len(fail)==13 and len({r['noise'] for r in plan})==26
    assert len({r['seed'] for r in plan})==4 and sum(int(r['prior']) for r in plan)==60
    arms=['old','ema','new']
    assert {(start(r),r['repeat'],r['arm']) for r in plan}=={(s,t,a) for s in fail for t in '01' for a in arms}
    for i,r in enumerate(plan):
        a=fail[start(r)];b=pool[start(r)]
        assert a['sdpo']=='1' and b['ok']=='0' and pool[r['seed'],a['sibling']]['ok']=='1'
        assert r['raw']==a['student']==b['sha256'] and r['src']==b['file']
        assert r['first']==a['first'] and r['task']==a['task'] and r['prior'] in ('0','1')
        assert r['arm']==arms[i%3] and r['t']=='256' and int(r['repeat'])==i//39
        assert int(r['noise'])==970000000+100*int(r['seed'])+2*int(r['rep'])+int(r['repeat'])
        assert all(plan[i-i%3][k]==r[k] for k in r if k!='arm')
        assert all(plan[i%39][k]==r[k] for k in r if k not in ('repeat','noise'))
    print('plan verified, 13 starts, 26 paired draws, 78 continuations')
    if sys.argv[1:]==['--plan']:return
    assert len(sys.argv)==1
    ep=table('episodes');checks=table('checked_78')
    assert len(ep)==len(checks)==78 and checks[:39]==table('checked_39') and checks[:6]==table('checked_first6')
    init={}
    for r,e,c in zip(plan,ep,checks):
        assert same(r,e) and e['sha256']==c['sha256']
        assert init.setdefault(start(e),e['initial'])==e['initial']
        assert 1<=int(e['n'])<=264 and (e['ok']=='1' or int(e['n'])==264)
        assert int(e['end']) in (0,1,2) and int(e['ok'])==int(e['end']=='2')<=int(e['target'])<=1
        assert (e['kept'] in ('0','1') if e['prior']=='1' else e['kept']=='NA')
        assert int(c['tokens'])==7*int(e['n']) and float(c['cmd_error'])<1e-8
        assert float(c['gap'])<2e-6 and max(float(c['lp_err']),float(c['h_err']))<1e-5
        assert 0<=int(c['grip_boundary'])<=int(c['boundary'])<=int(c['tokens'])
    metrics=['ok','kept','target','end']
    pairs=table('pairs');summ=table('summary')
    assert len(pairs)==52 and len(summ)==40
    for i,r in enumerate(pairs):
        o=ep[3*(i//2)];e=ep[3*(i//2)+1+i%2]
        assert all(r[k]==e[k] for k in ['arm','task','seed','rep','repeat','prior'])
        assert int(r['changed'])==(o['first_action']!=e['first_action'])
        for k in metrics:assert r[k]==('NA' if o[k]=='NA' else str(int(e[k])-int(o[k])))
    for arm in arms[1:]:
        net=[]
        for g in ['all','0','1','2','3']:
            for k in metrics:
                s,=[r for r in summ if (r['arm'],r['group'],r['measure'])==(arm,g,k)]
                q=[r for r in pairs if r['arm']==arm and g in ('all',r['task']) and r[k]!='NA']
                v=[int(r[k]) for r in q];n=len(v)
                assert int(s['n'])==n==int(s['starts'])*2==len({start(r) for r in q})*2
                assert [int(s[a]) for a in ('wins','losses','ties')]==[sum(x>0 for x in v),sum(x<0 for x in v),v.count(0)]
                assert abs(float(s['mean'])-sum(v)/n)<1e-12 if n else s['mean']=='NA'
                if k=='ok':net.append(sum(v))
        assert net[0]==sum(net[1:])
        print(arm,'minus old net [all,0,1,2,3]',net,'consistent improvement',net[0]>=4 and min(net[1:])>=0 and net[1:].count(0)<=1)
    print('steps',sum(int(r['n']) for r in ep),'boundaries',sum(int(r['boundary']) for r in checks),'grip',sum(int(r['grip_boundary']) for r in checks))
if __name__=='__main__':check()
