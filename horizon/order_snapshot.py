"""First achievement and sustained occupancy for independently audited training snapshots."""
from pathlib import Path
import sys
import numpy as np
from verify import read, save, sha
from order_support import summarize, order


def run(count):
    assert count in (48,64)
    folder = Path('horizon/event_sampling')/str(count)
    rows = read(folder/'episodes.csv')
    assert len(rows) == count and rows == read(Path('horizon/expand/episodes.csv'))[:count]
    data = []
    for r in rows[32:]:
        p = Path(r['file'])
        assert sha(p) == r['sha256']
        with np.load(p,allow_pickle=False) as x:
            pre, post = x['pre'], x['post']
            first, which = order(post)
            assert first == int(r['first']) and int(post[-1].all()) == int(r['ok'])
            # Last uninterrupted run until the terminal state, not the first transient hit.
            sustained = np.logical_and.accumulate(post[::-1],axis=0)[::-1]
            last, final = order(sustained)
            data.append(dict(task=int(r['task']), seed=int(r['seed']), rep=int(r['rep']),
                             ok=int(r['ok']), initial_goals=int(pre[0].sum()), order=which,
                             first=first, sustained=final, start=last,
                             lost=int((post<pre).any()), reversed_success=int(int(r['ok']) and which!=final)))
    summary = summarize(data)
    assert len(summary) == (count-32)//4 and all(r['n'] == 4 for r in summary)
    for r in summary:
        print(r)
    for name, table in [('order_detail',data),('order_summary',summary)]:
        dest=folder/(name+'.csv')
        if dest.exists():
            assert read(dest) == [{k:str(v) for k,v in row.items()} for row in table]
        else:
            save(dest,table)
    print('successful order boundary changes',sum(r['reversed_success'] for r in data))


if __name__=='__main__':
    run(int(sys.argv[1]))
