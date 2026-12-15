"""Check the planned paired intervention with paired rows and exclude empty retention risk sets.
From project root: python outputs/horizon/original_correction_check.py [--coverage]
"""
from pathlib import Path
import csv,sys,math
home=Path(__file__).resolve().parent
def rows(p):
    with p.open(encoding='utf8') as f:return list(csv.DictReader(f))
def key(r):return (r['seed'],r['rep'],r['t'])
def coverage():
    c=home/'original_evidence'
    cov=rows(c/'intervention_coverage.csv')
    assert len(cov)==34 and len(set(map(key,cov)))==34
    routes=rows(home/'original_teacher'/'routes.csv')
    choices=[]
    for task in '0123':
        for r in [r for r in routes if r['task']==task and r['sdpo']=='1'][:2]:
            for t in ['96','256']:choices.append((r['seed'],r['rep'],t))
    a={key(r):r for r in cov if r['planned']=='1'}
    assert choices==list(a) and len(a)==12
    cells={key(r):r for r in rows(c/'candidate_states.csv')}
    assert all(k in cells for k in choices)
    assert sum(int(r['prior_goals']) for r in a.values())==0
    print('Pre-intervention coverage',len(a),'pairs,',len(set(k[0] for k in a)),'layouts, retention NA')
    return a,cells
def report(groups):
    out=[]
    for g in ['all']+sorted({s for s,j,t in groups}):
        for measure in ['ok','target','end','retained']:
            v=[(int(b[measure])-int(a[measure]),w) for (s,j,t),(a,b,w) in groups.items()
                if g in ('all',s) and (measure!='retained' or int(a['start'])>0)]
            if not v:
                print(g,measure,'NA (no eligible pairs)')
                continue
            n=len(v);delta=sum(x for x,w in v)/n
            out.append((g,measure,n,sum(x>0 for x,w in v),sum(x<0 for x,w in v),sum(x==0 for x,w in v),delta,sum(x*w for x,w in v)/sum(w for x,w in v)))
    return out
def check():
    a,cells=coverage()
    path=home/'original_correction'
    plan,ep,checks,pairs=[rows(path/(x+'.csv')) for x in ('plan','episodes','checked','pairs')]
    assert len(plan)==len(ep)==len(checks)==2*len(pairs)==24
    for p,e,r in zip(plan,ep,checks):
        assert all(e[k]==v for k,v in p.items())
        assert e['sha256']==r['sha256'] and int(e['n'])*7==int(r['tokens'])
        assert int(e['start'])==int(a[key(e)]['prior_goals'])
        assert 0<int(e['n'])<=96 and (e['n']=='96' or e['ok']=='1')
        assert int(r['grip_miss'])==0 and float(r['max_cdf_gap'])<2.e-6 and float(r['cmd_error'])<1.e-8
    by={}
    for k,r,x,y in zip(a,pairs,ep[::2],ep[1::2]):
        assert key(r)==key(x)==key(y)==k and [x['arm'],y['arm']]==['student','teacher']
        assert all(x[q]==y[q] for q in ['initial','noise','start','raw','col'])
        assert x['prompt']!=y['prompt'] and int(r['changed'])==int(x['action']!=y['action'])
        for q in ['ok','target','end','retained']:assert int(r[q])==int(y[q])-int(x[q])
        w=float(cells[k]['raw_weight']);assert 0<w<=1
        by[k]=(x,y,w)
    assert len(by)==12
    summary=report(by)
    result=rows(home/'original_evidence'/'correction_summary.csv')
    print('group metric n wins losses ties mean weighted (descriptive)')
    for v in summary:
        s,=[r for r in result if r['seed']==v[0] and r['metric']==v[1]]
        for k,y in zip(('n','wins','losses','ties','mean','weighted'),v[2:]):assert math.isclose(float(s[k]),y,abs_tol=1.e-9)
        print(*v)
if __name__=='__main__':
    if sys.argv[1:]==['--coverage']:coverage()
    else:
        assert len(sys.argv)==1
        check()
