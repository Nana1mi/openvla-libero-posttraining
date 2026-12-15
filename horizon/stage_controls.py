"""Two-stage privileged controls for the two kitchen scenes. Training only."""
from pathlib import Path
import sys
import numpy as np
import torch
from full_groups import prepare, full_episode
from risk_train import train
from verify import read, save, sha

root = Path('horizon/stage_controls')
methods = ('terminal', 'phase', 'placement_only_change', 'closure_only_change')


def relative(x):
    x = np.asarray(x, dtype=float)
    if not len(x):
        return x
    return (x-x.mean())/(x.std()+1e-8)


def signals(first, ok, steps):
    first = np.asarray(first, dtype=int)
    ok = np.asarray(ok, dtype=int)
    placed = first > 0
    assert len(steps) == len(first) == len(ok) == 4
    assert np.isin(ok, [0, 1]).all() and not ok[~placed].any()
    assert ((first == -1) | placed).all()
    terminal = relative(ok)
    placement = relative(placed)
    closing = np.zeros(4)
    closing[placed] = relative(ok[placed])
    for i, step in enumerate(steps):
        after = (step >= first[i]) & placed[i]
        values = dict(terminal=np.full(len(step), terminal[i]),
                      phase=np.where(after, closing[i], placement[i]),
                      placement_only_change=np.where(after, terminal[i], placement[i]),
                      closure_only_change=np.where(after, closing[i], terminal[i]))
        np.testing.assert_allclose(values['phase']+values['terminal'],
                                   values['placement_only_change']+values['closure_only_change'])
        yield dict(placement=placement[i], closing=closing[i], early=int((~after).sum()), late=int(after.sum())), values


def test():
    steps = [np.arange(0, 40, 8)]*4
    rows = list(signals([9, 17, -1, -1], [1, 0, 0, 0], steps))
    assert rows[0][0]['early'] == 2 and rows[1][0]['early'] == 3
    assert rows[1][1]['phase'][2] > 0 and rows[1][1]['phase'][3] < 0
    assert rows[2][0]['late'] == 0 and (rows[2][1]['phase'] < 0).all()
    for t, y in [([-1]*4, [0]*4), ([1]*4, [0]*4), ([1]*4, [1]*4)]:
        assert all(not v['phase'].any() for _, v in signals(t, y, steps))
    rec = list(signals([8, 8, 8, 8], [1, 0, 1, 0], steps))
    assert rec[0][1]['phase'][0] == 0 and rec[0][1]['phase'][1] > 0
    print('passed stage boundaries, missing stages and all-equal groups')


def build(rows):
    b, groups = prepare(rows, 4, full_episode)
    parts = {m: [] for m in methods}
    log = []
    for lo in range(0, len(rows), 4):
        sub = rows[lo:lo+4]
        first = [int(r['first']) for r in sub]
        y = [int(r['ok']) for r in sub]
        steps = [b['step'][b['traj'] == j] for j in range(lo, lo+4)]
        for j, (detail, values) in enumerate(signals(first, y, steps)):
            i = lo+j
            assert groups[i]['seed'] == int(rows[i]['seed']) and groups[i]['rep'] == int(rows[i]['rep'])
            assert first[j] == -1 or first[j] <= int(rows[i]['n'])
            log.append(dict(**groups[i], first=first[j], **detail))
            for m in methods:
                parts[m].append(values[m])
    targets = {m: np.concatenate(parts[m]) for m in methods}
    np.testing.assert_array_equal(b['adv'], targets['terminal'])
    assert all(np.isfinite(v).all() for v in targets.values())
    return {k: torch.as_tensor(v, dtype=torch.float32) for k, v in b.items()}, targets, log


def main(count):
    assert not torch.cuda.is_available() and count in (16, 32)
    file = Path(f'horizon/event_sampling/{count}/episodes.csv')
    rows = read(file)
    assert len(rows) == count and rows == read(Path('horizon/expand/episodes.csv'))[:count]
    assert [(int(r['task']), int(r['seed']), int(r['rep'])) for r in rows] == [
        (i//16, 97100+100*(i//16)+(i%16)//4, i%4) for i in range(count)]
    assert sha(Path('horizon/event_sampling/16/episodes.csv')) == '5cda10b98df08f91064efa941701a44901b1a378e75ed2c095e1be43b10aca22'
    folder = root/str(count)
    folder.mkdir(parents=True, exist_ok=True)
    provenance = dict(source=sha(file), code=sha(Path(__file__)), trainer=sha(Path('horizon/risk_train.py')),
                      loader=sha(Path('horizon/full_groups.py')), check=sha(Path('horizon/expand.py')))
    if (folder/'inputs.csv').exists():
        assert read(folder/'inputs.csv') == [provenance]
    else:
        save(folder/'inputs.csv', [provenance])
    b, targets, log = build(rows)
    save(folder/'signals.csv', log)
    active = []
    stats = []
    for name, vec in targets.items():
        same = next((a for a in active if np.array_equal(vec, targets[a])), '')
        if vec.any() and not same:
            active.append(name)
        stats.append(dict(method=name, nonzero=int(np.count_nonzero(vec)),
                          opposite_to_terminal=int(np.sum(vec*targets['terminal'] < 0)),
                          changed=int(np.sum(vec != targets['terminal'])), duplicate=same))
    save(folder/'support.csv', stats)
    print('support', stats, flush=True)
    # The two-task SFT and vanilla heads are fitted by risk_train; never duplicate them here.
    plan = ['sft']+active if count == 16 else [m for m in active if m != 'terminal']
    index = folder/'updates.csv'
    rows_done = read(index) if index.exists() else []
    assert [r['method'] for r in rows_done] == plan[:len(rows_done)]
    for info in rows_done:
        assert sha(Path(info['path'])) == info['sha256']
    for m in plan[len(rows_done):]:
        dest = folder/(m+'.pt')
        sub = folder/m
        sub.mkdir(exist_ok=True)
        assert not dest.exists()
        if m != 'sft':
            b['grpo'] = torch.as_tensor(targets[m], dtype=torch.float32)
        head, info = train(b, 'sft' if m == 'sft' else 'grpo', sub)
        tmp = dest.with_suffix('.part')
        torch.save(head, tmp)
        tmp.replace(dest)
        info.update(method=m, path=str(dest), sha256=sha(dest))
        rows_done.append(info)
        save(index, rows_done)
        print(m, info['frames'], info['kl'], info['seconds'], flush=True)
    print('finished', count, 'trajectories', len(rows_done), 'heads')


if __name__ == '__main__':
    test()
    if len(sys.argv) > 1:
        main(int(sys.argv[1]))
