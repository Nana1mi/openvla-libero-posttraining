"""Historical scope audit. c_i is pre-action, p_i is the same pre-action state, t=0..n-1."""
import os,sys
import numpy as np
from witness import root,out,cohorts,sha,read,freeze

def diagnose(p,c):
    assert len(c)==len(p) and not p[0] and p.any()
    t=int(np.flatnonzero(p)[0])
    y=np.flatnonzero(c)
    hit=int(y[0]) if len(y) else -1
    return dict(first=t,contact=hit,early=int(0<=hit<t),same=int(hit==t),released=int(hit>t),
        wrong_at_first=int(hit>t and not p[hit]),lost_by_first=int(hit>t and not p[t:hit+1].all()),
        wrong_at_any=int(hit>t and (c & ~p).any()),lost_later=int(not p[t:].all()))

def run():
    assert sys.argv[1:]==['--check'] and os.environ['CUDA_VISIBLE_DEVICES']=='-1'
    for bit,expected in [('0001',(0,1,0)),('0010',(1,1,1)),('0100',(0,0,0)),('1000',(0,0,0))]:
        a=diagnose(np.array([0,1,0,1],bool),np.array(list(map(int,bit)),bool))
        assert tuple(a[k] for k in ('wrong_at_first','lost_by_first','wrong_at_any'))==expected
    src=read(out/'events.csv')
    assert len(src)==642
    records=[]
    for r in src:
        assert r['pool'] in cohorts
        f=root/r['pool']/'test'/(r['seed']+'_'+r['arm']+'.npz')
        assert sha(f)==r['sha256']
        a='AB'.index(r['first'])
        with np.load(f,allow_pickle=False) as z:
            p=z['pre'][:,-2+a].astype(bool)
            c=z['contact'][:,1-a].astype(bool)
            assert np.array_equal(p[1:],z['post'][:-1,-2+a])
            if len(p)==int(r['t']):
                assert r['ok']=='0'
                continue
            result=diagnose(p,c)
            assert result['first']==int(r['t'])
            assert result['early']==int(r['y']=='violation') and result['same']==int(r['y']=='tie')
            assert r['y']!='met' or result['released'] or result['contact']==-1
            records.append(dict(**{k:r[k] for k in ('pool','seed','task','arm','ok','sha256')},placed=r['first'],**result))
    assert sum(r['ok']=='1' for r in records)==349
    freeze('release.csv',records)
    sums=[]
    for task in ['2','3']:
        for target in ['A','B']:
            for ok in ['1','0']:
                s=[r for r in records if r['task']==task and r['placed']==target and r['ok']==ok]
                agg=dict(task=task,target=target,ok=ok,n=len(s),layouts=len({r['seed'] for r in s}),untouched=sum(r['contact']==-1 for r in s),
                         **{k:sum(r[k] for r in s) for k in result if k not in ('first','contact')})
                assert agg['early']+agg['same']+agg['released']+agg['untouched']==len(s)
                print(*agg.values())
                sums.append(agg)
    freeze('release_summary.csv',sums)
if __name__=='__main__':run()
