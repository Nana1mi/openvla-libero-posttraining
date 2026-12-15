"""Independent development summary. Run after handoff_cpu has verified the full table."""
from pathlib import Path
import csv,math,sys
root=Path(__file__).resolve().parent/'handoff'
def read(n):
    with (root/(n+'.csv')).open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def check():
    rows=read('rows');plan=read('plan')
    assert len(plan)==320 and len({r['seed'] for r in plan})==80
    pos=[r for r in plan if r['ok']=='1'];assert len(pos)==156
    assert len(rows)<=312
    for i,r in enumerate(rows):
        p=pos[i//2]
        assert r['raw']==p['sha256'] and all(r[k]==p[k] for k in ['seed','task','rep','n'])
        assert r['arm']==['pause','lift'][i%2]
        t=r['tail'];h=r['hits']
        assert len(t)==64 and len(h)==32 and set(t+h)<=set('01')
        assert int(r['stable'])==('0' not in t[-16:]) and int(r['final'])==(t[-2:]=='11')
        assert int(r['always'])==('0' not in t) and int(r['free'])==('1' not in h[-8:])
        assert 0<=float(r['end_mm'])<=float(r['peak_mm'])<math.inf
        if i%2:
            prev=rows[i-1]
            assert prev['start']==r['start'] and prev['initial_contact']==r['initial_contact']
            assert prev['tail'][:16]==t[:16] and prev['hits'][:8]==h[:8]
    print('verified prefix',len(rows),'steps',sum(int(r['n']) for r in rows),32*len(rows))
    if sys.argv[1:]==['--prefix']:return
    assert len(rows)==312
    out=[]
    for g in ['all','0','1','2','3']:
        v=[r for r in rows if g in ('all',r['task'])]
        seeds={r['seed'] for r in v}
        a={r['seed'] for r,s in zip(v[::2],v[1::2]) if r['stable']!=s['stable']}
        b={t for t in seeds if len({r['stable'] for r in v[1::2] if r['seed']==t})==2}
        for arm in ['pause','lift']:
            q=[r for r in v if r['arm']==arm]
            out.append(dict(group=g,arm=arm,layouts=len(seeds),discordant=len(a),mixed_lift=len(b),both=len(a&b),n=len(q),
                  detached_stable=sum(r['free']==r['stable']=='1' for r in q),**{k:sum(int(r[k]) for r in q) for k in ['initial_contact','always','stable','free','final']}))
    p=root/'summary.csv'
    if not p.exists():
        with p.with_suffix('.tmp').open('w',encoding='utf8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(out[0]),lineterminator='\n');w.writeheader();w.writerows(out)
        p.with_suffix('.tmp').replace(p)
    assert read('summary')==[{k:str(v) for k,v in r.items()} for r in out]
    print('passed screening thresholds',all(out[0][k]>=6 and sum(r[k]>0 for r in out[2::2])>=2 for k in ['discordant','mixed_lift']))
if __name__=='__main__':check()
