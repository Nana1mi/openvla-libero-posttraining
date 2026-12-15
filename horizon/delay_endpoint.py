"""Run after delay has fully passed. Secondary descriptive analyses only."""
from delay_check import d,read,check
import csv,sys,itertools,math
def fixed(name,rows):
    path=d/'eval'/(name+'.csv')
    if not path.exists():
        with path.with_suffix('.tmp').open('w',encoding='utf8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
        path.with_suffix('.tmp').replace(path)
    assert read('eval/'+name)==[{k:str(v) for k,v in x.items()} for x in rows]
def stats(ep):
    arms=['base','early','late','random','both']
    by={(e['seed'],e['arm']):int(e['ok']) for e in ep}
    rows=[];splits=[];net=[]
    for g in ['all','0','1','3']:
        s=sorted({e['seed'] for e in ep if g in ('all',e['task'])})
        assert len(s)==(36 if g=='all' else 12)
        old=[t for t in s if by[t,'base']];new=[t for t in s if not by[t,'base']]
        for a in arms:
            ok=sum(by[t,a] for t in s);kept=sum(by[t,a] for t in old);extra=sum(by[t,a] for t in new)
            assert kept+extra==ok
            rows.append(dict(task=g,arm=a,n=len(s),success=ok,base_success=len(old),kept=kept,lost=len(old)-kept,
                             base_failure=len(new),extra=extra))
        diff=[by[t,'late']-by[t,'early'] for t in s];net.append(sum(diff))
        for label,q in [('base_success',old),('base_failure',new)]:
            z=[by[t,'late']-by[t,'early'] for t in q]
            splits.append(dict(task=g,stratum=label,n=len(q),wins=z.count(1),losses=z.count(-1),ties=z.count(0),net=sum(z)))
        assert sum(r['net'] for r in splits[-2:])==net[-1]
    assert net[0]==sum(net[1:])
    return rows,splits,net
def main():
    assert len(sys.argv)==1
    assert (d/'eval'/'checked_180.csv').is_file() and (d/'eval'/'pairs.csv').is_file(),'endpoint absent'
    check()
    ck=read('eval/checked_180')
    for f in (d/'eval').glob('blind_*.csv'):
        n=int(f.stem.split('_')[-1]);assert read('eval/'+f.stem)==ck[:n]
    a,b,net=stats(read('eval/episodes'))
    fixed('retention',a);fixed('strata',b)
    overall={t['arm']:t['success'] for t in a if t['task']=='all'}
    for sign,arm in [(1,'late'),(-1,'early')]:
        v=[sign*x for x in net[1:]]
        gate=sign*net[0]>=4 and sum(x>0 for x in v)>=2 and min(v)>=0 and overall[arm]>max(overall['base'],overall['random'])
        print(arm,'gate',gate,'versus both',overall[arm]-overall['both'])
    print('late - early all and tasks',net,'scores',overall)
if __name__=='__main__':main()
