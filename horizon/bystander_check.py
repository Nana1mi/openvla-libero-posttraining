"""Recompute the predeclared object-level evidence tests at the layout level."""
from pathlib import Path
import csv,hashlib
root=Path(__file__).resolve().parent/'bystander'
def read(name):
    with (root/(name+'.csv')).open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def fixed(name,out):
    p=root/(name+'.csv')
    if not p.exists():
        with p.with_suffix('.tmp').open('w',encoding='utf8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(out[0]),lineterminator='\n');w.writeheader();w.writerows(out)
        p.with_suffix('.tmp').replace(p)
    assert read(name)==[{k:str(v) for k,v in x.items()} for x in out]
def main():
    plan=read('plan');ep=read('episodes');v=read('events')
    assert len(plan)==len(ep)==len({r['seed'] for r in ep})==36
    assert len(v)==len({(r['seed'],r['item']) for r in v})==144
    assert [sum(int(r['ok']) for r in ep if r['task']==str(k)) for k in range(3)]==[9,8,11]
    rows=[]
    for p,r in zip(plan,ep):
        s=r['seed'];k=int(r['task']);assert p['seed']==s and p['task']==r['task']
        q=[e for e in v if e['seed']==s];assert len(q)==[5,2,5][k]
        a=root/'raw'/(s+'.npz')
        if a.exists():assert hashlib.sha256(a.read_bytes()).hexdigest()==r['sha256']
        for t in q:
            assert all(t[j]==r[j] for j in ['task','n','ok'])
            assert float(t['peak_mm'])>=float(t['end_mm'])>=0
            assert int(t['motion'])==(float(t['peak_mm'])>5)
            assert int(t['final'])==(float(t['end_mm'])>5)
            assert t['c4']<=t['contact'] and t['m4']<=t['motion']
        def miss(a,b):return int(any(e[a]=='1' and e[b]=='0' for e in q))
        def varied(a):return int(len({e[a] for e in q})==2)
        rows.append(dict(task=k,seed=s,ok=int(r['ok']),n=int(r['n']),c_only=miss('contact','motion'),
           m_only=miss('motion','contact'),vary_C=varied('contact'),vary_M=varied('motion'),
           hidden=miss('motion','final'),miss_C4=miss('contact','c4'),miss_M4=miss('motion','m4'),
           any_C=int(any(e['contact']=='1' for e in q)),any_M=int(any(e['motion']=='1' for e in q))))
    fixed('layouts',rows);out=[]
    for ok in [1,0]:
        for k in ['all',0,1,2]:
            q=[e for e in rows if e['ok']==ok and k in ('all',e['task'])]
            out.append(dict(task=k,ok=ok,layouts=len(q),**{j:sum(e[j] for e in q) for j in list(rows[0])[3:]}))
    fixed('summary',out)
    gate=all(out[0][j]>=4 and sum(t[j]>0 for t in out[1:4])>=2 for j in ['c_only','m_only']) and max(out[0]['vary_C'],out[0]['vary_M'])>=4 and out[0]['hidden']>=4
    print('verified',sum(r['n'] for r in rows),'gate',gate)
if __name__=='__main__':main()
