"""Separate predicate occupancy from transitions without changing stored rollout metadata."""
import sys
from pathlib import Path

import numpy as np
from expand import tasks, progress, root
from verify import read, save, sha


def events(k, pre, post):
    j = tasks[k][-1]
    assert k in (0, 1) and tasks[k][2][j] == 'in' and tasks[k][2][1-j] == 'close'
    assert pre.shape == post.shape == (len(pre), 2) and len(pre)
    assert np.isin(pre, [0, 1]).all() and np.isin(post, [0, 1]).all()
    np.testing.assert_array_equal(pre[1:], post[:-1])
    assert not pre.all(1).any()
    a, b = pre[:, j].astype(bool), post[:, j].astype(bool)
    c, d = pre[:, 1-j].astype(bool), post[:, 1-j].astype(bool)
    close, insert = ~c & d, ~a & b
    empty = close & ~b
    loss = a & ~b
    hit = b & d
    assert not hit[:-1].any()
    assert int(insert.sum()) - int(loss.sum()) == int(b[-1]) - int(a[0])
    assert int(close.sum()) - int((c & ~d).sum()) == int(d[-1]) - int(c[0])
    finish = ['after_insert', 'together', 'already_closed']
    cases = [hit & close & a, hit & close & insert, hit & c & insert]
    np.testing.assert_array_equal(np.stack(cases).sum(0), hit.astype(int))
    def first(v):
        ix = np.flatnonzero(v)
        return int(ix[0])+1 if len(ix) else -1
    result = dict(start_closed=int(c[0]), start_in=int(a[0]),
                  empty_occupancy=int((d & ~b).any()), empty_frames=int((d & ~b).sum()),
                  empty_event=int(empty.any()), empty_count=int(empty.sum()),
                  empty_first=first(empty), empty_reopened=int((c & ~d & np.maximum.accumulate(empty)).any()),
                  first_insert=first(insert), insert_count=int(insert.sum()),
                  lost_in=int(loss.any()), loss_count=int(loss.sum()),
                  reinserted=int((insert & np.maximum.accumulate(loss)).any()),
                  ok=int(hit[-1]), terminal_in=int(b[-1]), terminal_closed=int(d[-1]))
    result.update({key: int(v.any()) for key, v in zip(finish, cases)})
    assert result['empty_occupancy'] == progress(k, post)['empty_close']
    assert result['empty_event'] <= result['empty_occupancy']
    return result


def tests():
    for k in (0, 1):
        def run(seq):
            # State code = object inside + 2 * closed, independent of BDDL column order.
            states = np.array([(v % 2, v // 2) for v in seq])
            if k == 0:
                states = states[:, ::-1]
            return events(k, states[:-1], states[1:])
        r = run([2, 2, 0, 1, 3])
        assert r['start_closed'] == r['empty_occupancy'] == r['after_insert'] == 1
        assert r['empty_event'] == r['empty_reopened'] == 0
        r = run([0, 2, 2, 0, 1, 0, 1, 3])
        assert r['empty_count'] == r['empty_reopened'] == r['loss_count'] == r['reinserted'] == 1
        assert r['insert_count'] == r['empty_frames'] == 2 and r['first_insert'] == 4
        assert run([0, 3])['together'] == run([2, 3])['already_closed'] == 1
        assert run([1, 2])['lost_in'] == run([0, 2, 0, 2])['empty_event'] == 1
        assert run([0, 0])['first_insert'] == -1 and run([0, 2])['ok'] == 0
        for seq in ([0, 3, 0], [0, 4], [3, 3]):
            try:
                run(seq)
            except AssertionError:
                continue
            raise AssertionError(seq)
    print('passed two predicate orders, initial occupancy, reversals, terminal causes and invalid traces')


def audit():
    source = root/'episodes.csv'
    table = read(source)
    assert len(table) in (16, 32, 48, 64)
    data = [r for r in table if int(r['task']) in (0, 1)]
    expected = [(k, 97100+100*k+j, rep) for k in range(min(2, len(table)//16))
                for j in range(4) for rep in range(4)]
    assert [(int(r['task']), int(r['seed']), int(r['rep'])) for r in data] == expected
    details = []
    for r, (k, s, rep) in zip(data, expected):
        p = root/'raw'/f'{s}_{rep}.npz'
        assert str(p) == r['file'] and sha(p) == r['sha256']
        with np.load(p, allow_pickle=False) as x:
            assert (int(x['task']), int(x['seed']), int(x['rep'])) == (k, s, rep)
            assert str(x['initial']) == r['initial'] and len(x['pre']) == int(r['n'])
            e = events(k, x['pre'], x['post'])
            assert e['ok'] == int(r['ok']) == int(x['reward'][-1] > 0)
            assert e['empty_occupancy'] == int(r['empty_close'])
            assert e['lost_in'] == int(r['lost']) or e['start_in']
            details.append(dict(task=k, seed=s, rep=rep, **e, sha256=r['sha256']))
    summary = []
    for k in sorted({r['task'] for r in details}):
        sub = [r for r in details if r['task'] == k]
        keys = [a for a in e if a not in ('empty_first', 'first_insert')]
        totals = {a: sum(r[a] for r in sub) for a in keys}
        summary.append(dict(task=k, trajectories=len(sub), **totals,
                            recovered_empty=sum(r['empty_event']*r['ok'] for r in sub),
                            recovered_loss=sum(r['lost_in']*r['ok'] for r in sub)))
        print(summary[-1])
    folder = Path('horizon/kitchen_events')/str(len(details))
    folder.mkdir(parents=True, exist_ok=True)
    for name, rows in [('events', details), ('summary', summary)]:
        p = folder/f'{name}.csv'
        if p.exists():
            assert read(p) == [{key: str(value) for key, value in r.items()} for r in rows]
        else:
            save(p, rows)


if __name__ == '__main__':
    tests()
    if sys.argv[1:] == ['--audit']:
        audit()
