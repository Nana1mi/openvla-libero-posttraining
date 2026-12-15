"""Independently validate all assignments before counting effects."""
from pathlib import Path
import csv,sys
d=Path(__file__).resolve().parent/'credit'
def read(p):
    with p.open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def fixed(p,rows):
    if not p.exists():
        with p.open('x',encoding='utf8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    assert read(p)==[{k:str(v) for k,v in r.items()} for r in rows]
def main():
    plan=read(d/'plan.csv');rows=read(d/'rows.csv')
    expected=[e for pool in ['expand','breadth','retest_pool'] for e in read(d.parent/pool/'episodes.csv') if e['rep']=='0']
    assert len(plan)==len(expected)==len({p['seed'] for p in plan})==80 and 0<len(rows)<=320
    for p,r in zip(plan,expected):
        assert all(p[k]==r[k] for k in r)
        assert 0<=int(p['t'])<=int(p['n'])-34
        a,b=float(p['open0']),float(p['open1'])
        assert min(a,b,1-a,1-b)==float(p['minimum'])>=0
    for i,r in enumerate(rows):
        p=plan[i//4];m=['00','10','01','11'][i%4];n=int(r['n']);t=int(p['t'])
        assert r['mask']==m and all(p[k]==r[k] for k in ['seed','sha256','t','task'])
        assert r['start']==rows[i-i%4]['start'] and len(r['start'])==64
        assert t+1<=n<=int(p['n']) and (r['y']=='1' or n==int(p['n']))
        assert r['final'] in ('00','01','10','11') and int(r['y'])==int(r['final']=='11')
        assert int(r['applied'])==m[:n-t].count('1')
        if n>t+1:assert len(r['post'])==64 and abs(float(r['ctrl']))<=1
        if m=='00':assert p['ok']==r['y'] and r['n']==p['n']
        if m in ('01','11') and rows[i-2]['n']==str(t+1):assert n==t+1
    print('verified credit prefix',len(rows))
    if sys.argv[1:]==['--blind']:return
    assert len(rows)==320
    out=[]
    for i,p in enumerate(plan):
        part=rows[4*i:4*i+4];a,b,c,e=[int(r['y']) for r in part];l=b-a;h=e-c
        only=int(e and not (a or b or c) and part[3]['applied']=='2')
        out.append(dict(task=p['task'],seed=p['seed'],factual=a,pattern=''.join(r['y'] for r in part),d0=l,d1=h,
               interaction=h-l,reverse=int(l*h<0),one_zero=int((l==0)!=(h==0)),joint_only=only,
               supported=only*int(float(p['minimum'])>=.05),joint_break=int(a and b and c and not e),
               steps=sum(int(r['n']) for r in part)))
    fixed(d/'effects.csv',out)
    summary=[]
    for g in ['all','0','1','2','3']:
        v=[r for r in out if g in ('all',r['task'])]
        summary.append(dict(group=g,n=len(v),failure=sum(1-r['factual'] for r in v),
            **{k:sum(r[k] for r in v) for k in ['joint_only','supported','joint_break','reverse','one_zero','steps']}))
    fixed(d/'summary.csv',summary)
    print('screen passed',summary[0]['joint_only']>=6 and sum(r['joint_only']>=2 for r in summary[1:])>=2 and summary[0]['supported']>=4)
if __name__=='__main__':main()
