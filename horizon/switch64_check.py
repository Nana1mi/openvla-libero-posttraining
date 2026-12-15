"""Rebuild both paired comparisons in the predeclared development screen."""
import csv, math, sys
from pathlib import Path
root=Path(__file__).resolve().parent/'switch64'
def read(name):
    with (root/(name+'.csv')).open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def fixed(name,rows):
    p=root/(name+'.csv')
    if not p.exists():
        with p.with_suffix('.tmp').open('w',newline='',encoding='utf8') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
        p.with_suffix('.tmp').replace(p)
    assert read(name)==[{k:str(v) for k,v in r.items()} for r in rows]
def exact(w,l):
    n=w+l
    return min(1.,2*sum(math.comb(n,i) for i in range(min(w,l)+1))/2**n)
def main():
    plan=read('plan');twins={(r['seed'],r['pair']):r for r in read('twin')}
    arms=['HHB','PHB','HHA','PHA','PPB']
    seeds=sorted({r['seed'] for r in plan})
    assert len(seeds)==16 and len(twins)==48 and len(plan)==80
    assert {(r['seed'],r['arm']) for r in plan}=={(s,a) for s in seeds for a in arms}
    for s in seeds:
        assert len({r['noise'] for r in plan if r['seed']==s})==1
        assert twins[s,'HH']['initial']==twins[s,'PH']['initial']
        assert twins[s,'PH']['actions']==twins[s,'PP']['actions']
    if sys.argv[1:]==['--plan']:print('verified switch64 plan');return
    rows=read('episodes');assert len(rows)==80 and rows==read('checked_80')
    for e,r in zip(rows,plan):
        assert all(e[k]==v for k,v in r.items())
        assert e['start']==twins[e['seed'],e['arm'][:2]]['start']
        assert int(e['tokens'])==7*int(e['n']) and 1<=int(e['n'])<=192
        assert float(e['cmd_error'])<1e-8 and float(e['gap'])<2e-6 and max(float(e['lp_err']),float(e['h_err']))<1e-5
        a=e['arm'];other='A' if a[-1]=='B' else 'B'
        assert int(e['ok'])==int(e[a[-1]]=='1' and (a=='PPB' or e[other]=='0'))
        assert e['ok']=='1' or e['n']=='192' or (a!='PPB' and e[other]=='1')
    pairs=[]
    for s in seeds:
        v={r['arm']:r for r in rows if r['seed']==s}
        for p in ['HH','PH']:
            for key in ['start','image','noise','raw']:
                assert v[p+'A'][key]==v[p+'B'][key]
        z={a:int(v[a]['ok']) for a in arms}
        pairs.append(dict(seed=s,task=v['HHB']['task'],**z,dB=z['PHB']-z['HHB'],dA=z['PHA']-z['HHA'],dPP=z['PPB']-z['PHB']))
    fixed('contrasts',pairs)
    out=[]
    for g in ['all','2','3']:
        q=[r for r in pairs if g in ('all',r['task'])];assert len(q)==(16 if g=='all' else 8)
        for m in ['dB','dA','dPP']:
            v=[r[m] for r in q];w=v.count(1);l=v.count(-1)
            out.append(dict(group=g,metric=m,n=len(q),wins=w,losses=l,ties=v.count(0),net=w-l,p=exact(w,l),
                tradeoff=sum(r['dB']==1 and r['dA']==-1 for r in q),**{a:sum(r[a] for r in q) for a in arms}))
    fixed('summary',out)
    print('verified 80, steps',sum(int(r['n']) for r in rows),'boundaries',sum(int(r['boundary']) for r in rows), 'grip',sum(int(r['grip_boundary']) for r in rows))
if __name__=='__main__':main()
