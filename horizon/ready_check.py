"""Standard library verification. No partial scores; paired layout is the unit."""
from pathlib import Path
import csv,sys,math,hashlib
d=Path(__file__).resolve().parent/'ready'
def read(s):
    with (d/(s+'.csv')).open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def fixed(name,rows):
    p=d/(name+'.csv')
    if not p.exists():
        with p.open('x',encoding='utf8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
            w.writeheader();w.writerows(rows)
    assert read(name)==[{k:str(v) for k,v in r.items()} for r in rows]

def compare(x,y):
    z=[a-b for a,b in zip(x,y)]
    w=z.count(1);l=z.count(-1)
    p=min(1.,2*sum(math.comb(w+l,i) for i in range(min(w,l)+1))/2**(w+l))
    return dict(wins=w,losses=l,ties=z.count(0),net=w-l,p=p)

def verify():
    modes='WGHM';seeds=range(181100,181124)
    assert compare([1]*5,[0]*5)['p']==0.0625 and compare([1],[1])['p']==1
    tab=read('templates');plan=read('plan');src=read('sources')
    assert len(src)==len({(r['seed'],r['arm']) for r in src})==96
    assert all(sum(r['arm']==a for r in src)==24 for a in ['A0','B0','A1','B1'])
    assert not {r['seed'] for r in src}&{str(s) for s in seeds}
    assert len(tab)==160 and len(plan)==192
    for q,(m,t) in zip(tab,[(m,t) for m in modes for t in range(40)]):
        assert q['mode']==m and int(q['t'])==t
        for j in range(6):
            v=float(q['u'+str(j)]);assert math.isfinite(v) and (m!='W' or v==0)
    starts={};pairs={};prompts={};pics={}
    for q,(g,m,s) in zip(plan,[(g,m,s) for g in 'AB' for m in modes for s in seeds]):
        assert (q['goal'],q['mode'],int(q['seed']),int(q['noise']))==(g,m,s,100*s+81)
        assert starts.setdefault(s,q['start'])==q['start']
        key=(q['branch'],q['witness'])
        assert pairs.setdefault((s,m),key)==key
        assert prompts.setdefault(g,q['text'])==q['text']
    assert len(set(starts.values()))==24 and len(set(prompts.values()))==2
    if sys.argv[1:]==['--plan']:
        print('verified plan 192 and paired prefixes');return
    assert not sys.argv[1:]
    rows=read('episodes')
    assert len(rows)==192 and rows==read('checked')
    for f in d.glob('checked_*.csv'):
        n=int(f.stem.split('_')[-1]);assert n%12==0 and read(f.stem)==rows[:n]
    table={};valid={}
    for r,q in zip(rows,plan):
        assert all(r[k]==v for k,v in q.items())
        s,m,g=int(r['seed']),r['mode'],r['goal']
        assert pics.setdefault((s,m),r['image'])==r['image']
        assert valid.setdefault((s,m),r['valid'])==r['valid'] and r['valid'] in ('0','1')
        assert int(r['tokens'])==int(r['n'])*7 and 0<int(r['n'])<=320
        assert float(r['cmd_error'])<1e-8 and float(r['gap'])<2e-6
        assert r['end'].count('1')>=2 or int(r['n'])==320
        assert int(r['exact'])==int(r['end']=={'A':'1010000','B':'0101000'}[g])
        assert int(r['ok'])==int(r['valid'])*int(r['exact'])
        table[m,s,g]=int(r['ok'])
    assert len(table)==192 and len({r['prompt'] for r in rows})==2
    layout=[];summary=[];joint={}
    for m in modes:
        sub=[r for r in rows if r['mode']==m];j=[]
        for s in seeds:
            a,b=table[m,s,'A'],table[m,s,'B']
            layout.append(dict(mode=m,seed=s,A=a,B=b,both=a*b,either=max(a,b),valid=valid[s,m]))
            j.append(a*b)
        joint[m]=j
        group=[r for r in layout if r['mode']==m]
        summary.append(dict(mode=m,**{k:sum(r[k] for r in group) for k in ['A','B','both','either']},
            violations=sum(r['valid']=='0' for r in group),exact=sum(int(r['exact']) for r in sub),
            mismatch=sum(r['end'].count('1')>=2 and r['exact']=='0' for r in sub),
            timeout=sum(r['end'].count('1')<2 for r in sub),steps=sum(int(r['n']) for r in sub),
            boundaries=sum(int(r['boundary']) for r in sub)))
    contrasts=[dict(contrast='M-'+m,**compare(joint['M'],joint[m])) for m in 'WGH']
    b=summary[-1];p=contrasts[0]
    advance=p['net']>=4 and p['p']<=.10 and min(c['net'] for c in contrasts[1:])>=2 and b['violations']==0 and all(b[g]>=summary[0][g] for g in 'AB')
    fixed('layouts',layout);fixed('summary',summary);fixed('pairs',contrasts)
    fixed('decision',[dict(advance=int(advance))])
    print('verified ready 192, advance',advance)

if __name__=='__main__':verify()
