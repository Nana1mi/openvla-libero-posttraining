"""Check whether action caches include predicate changes or only their aftermath."""
from pathlib import Path
import sys
import numpy as np
from expand import root, check, stride, tasks
from verify import read, save, sha


def count(pre, post, ix):
    assert len(pre) == len(post) > 0
    np.testing.assert_array_equal(pre[1:], post[:-1])
    full = np.r_[pre, post[-1]].astype(int)
    changes = np.flatnonzero(np.diff(full))
    seen = full[np.r_[ix, len(pre)]]
    sparse = int(np.count_nonzero(np.diff(seen)))
    assert len(changes) >= sparse and (len(changes)-sparse) % 2 == 0
    # Include the terminal label in event counting, never as an action input.
    return dict(changes=len(changes), cancelled_pairs=(len(changes)-sparse)//2,
                sampled_change_actions=int(np.isin(changes, ix).sum()),
                cached_positive=int(pre[ix].any()), ever_positive=int(full.any()),
                missed_nonterminal=int(pre.any() and not pre[ix].any()),
                terminal_only=int(not pre.any() and post[-1]))


def tests():
    def run(seq):
        x = np.array(seq)
        return count(x[:-1], x[1:], np.arange(0, len(x)-1, stride))
    a = run([0, 1, 0, 0, 0])
    assert a['sampled_change_actions'] == a['missed_nonterminal'] == a['cancelled_pairs'] == 1
    b = run([0]*9+[1])
    assert b['terminal_only'] == b['sampled_change_actions'] == 1 and b['cancelled_pairs'] == 0
    c = run([1, 1, 1, 1])
    assert c['cached_positive'] and not c['changes']
    d = run([0]*7+[1]*5)
    assert d['cached_positive'] and not d['sampled_change_actions'] and d['changes'] == 1
    print('passed: hidden reversal, terminal-only, initial occupancy, sustained change')


def audit():
    rows = read(root/'episodes.csv')
    assert len(rows) in (16, 32, 48, 64)
    details, totals = [], []
    for i, r in enumerate(rows):
        k, j = divmod(i, 16)
        s, rep = 97100+100*k+j//4, j%4
        p = root/'raw'/f'{s}_{rep}.npz'
        assert r == {key: str(val) for key, val in check(p, k, s, rep).items()}
        with np.load(p, allow_pickle=False) as x:
            ix = x['idx']
            for col in (0, 1):
                v = count(x['pre'][:, col], x['post'][:, col], ix)
                details.append(dict(task=k, seed=s, rep=rep, column=col, name=tasks[k][2][col],
                                    ok=int(r['ok']), n=int(r['n']), frames=len(ix), **v))
    for k in range(len(rows)//16):
        for col in (0, 1):
            sub = [r for r in details if r['task'] == k and r['column'] == col]
            assert len(sub) == 16
            successes = [sum(r['ok'] for r in sub if r['seed'] == s) for s in sorted({r['seed'] for r in sub})]
            info = dict(task=k, column=col, name=tasks[k][2][col], successes=' '.join(map(str, successes)),
                        mixed=sum(0 < a < 4 for a in successes),
                        **{key: sum(r[key] for r in sub) for key in ('ok', 'n', 'frames', *v)})
            print(info)
            totals.append(info)
    out = Path('horizon/event_sampling')/str(len(rows))
    out.mkdir(parents=True, exist_ok=True)
    for name, table in [('episodes', rows), ('details', details), ('summary', totals)]:
        path = out/(name+'.csv')
        if path.exists():
            assert read(path) == [{a: str(b) for a, b in r.items()} for r in table]
        else:
            save(path, table)
    print('audited', len(rows), 'episodes', sha(out/'episodes.csv'))


if __name__ == '__main__':
    tests()
    if sys.argv[1:] == ['--audit']:
        audit()
