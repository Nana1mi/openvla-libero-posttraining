"""Measure the training data's support for either ordering, by physical layout."""
from pathlib import Path
import sys
import numpy as np
from verify import read,save,sha
from branch_audit import order

def summarize(events):
    out=[]
    for k,s in sorted({(e['task'],e['seed']) for e in events}):
        part=[e for e in events if (e['task'],e['seed'])==(k,s)]
        assert len({e['initial_goals'] for e in part})==1
        usable=[e for e in part if not e['initial_goals']]
        counts={o:sum(e['order']==o for e in usable) for o in ('first','second','both','neither')}
        good={o+'_ok':sum(e['order']==o and e['ok'] for e in usable) for o in ('first','second','both')}
        ok=sum(e['ok'] for e in part)
        out.append(dict(task=k,seed=s,n=len(part),ok=ok,initial_nonempty=len(part)-len(usable),
                        mixed=int(0<ok<len(part)),both_orders_ok=int(min(good['first_ok'],good['second_ok'])>0),**counts,**good))
    return out

def report(table,folder):
    rows=summarize(table);save(folder/'training_order.csv',rows)
    for k in sorted({r['task'] for r in rows}):
        sub=[r for r in rows if r['task']==k]
        total={key:sum(r[key] for r in sub) for key in ('n','ok','initial_nonempty','mixed','both_orders_ok','neither','first_ok','second_ok','both_ok')}
        for o in ('first','second'):total[o+'_layouts']=sum(r[o+'_ok']>0 for r in sub)
        print('task',k,'layouts',len(sub),total)

def collect(test):
    folder=Path('horizon/rep' if test else 'horizon/expand');table=read(folder/'episodes.csv');events=[]
    if not test:assert len(table)==64 and len(read(folder/'audit.csv'))==16
    for row in table:
        k,s=int(row['task']),int(row['seed'])
        if not test and k not in (2,3):continue
        if test and row['arm']!='base':continue
        path=folder/'test'/f'{s}_base.npz' if test else Path(row['file'])
        assert sha(path)==row['sha256']
        with np.load(path) as x:
            post=x['post'][:,-2:];t,which=order(post);ok=int(row['ok'])
            assert t==int(row['first']) and int(post[-1].all())==ok
            events.append(dict(task=k,seed=s,initial_goals=int(x['pre'][0,-2:].sum()),order=which,ok=ok))
    assert len(events)==(12 if test else 32)
    if test:
        fake=[dict(task=2,seed=s,initial_goals=int(s==2),order=o,ok=int(o!='neither'))
              for s in (1,2) for o in ('first','second','both','neither')]
        a,b=summarize(fake);assert a['both_orders_ok']==a['mixed']==1 and b['both_orders_ok']==0 and b['initial_nonempty']==4
        assert all(not r['both_orders_ok'] for r in summarize(events))
        print('order checks passed: 12 historical base records and synthetic mixed and nonempty starts')
    else:report(events,folder)

if __name__=='__main__':collect('--test' in sys.argv)
