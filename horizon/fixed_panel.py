"""Audit fixed-policy paired rollouts. Discovery never enters the replication estimate."""
import csv
import hashlib
from pathlib import Path

import numpy as np
from verify import compare, read, save, sha

root = Path('horizon')
old = Path('pcsd/segment')
arms = ('base', 'sft', 'opsd')
checks = {
    'horizon/rep/weights.csv': 'a29e438903592367c79f3a70a5b0a05a3566ba192881f5d916c14879721aebc4',
    'horizon/transfer/weights.csv': 'f900310375dc28e52499b6b49996d19e4c82bef5596bb003c6551ad1ee4f29b4',
    'horizon/rep/episodes.csv': '695946ee20069e86e40a6f947b17f129eae281bbdab22f6c072f882f2a1de36b',
    'pcsd/segment/test.csv': '67232bf8e96291483a2a34fa9c0df17de70a019749a8c942ccc395edce1fc54a',
    'pcsd/segment/manifest.csv': '3e5ff9737c313faa54e5069a49bb6ca846868d637bd9a01f5e7244abc42d66f8',
    'pcsd/segment/ck/sft.pt': '091bbd26ef79e393117c850804bc571886196734209ddfabe743b68a4a049c71',
    'pcsd/segment/ck/opsd.pt': 'c3a13908405668f4ca36ada7a8c269acb8c68f6c64b6ad147e8a6f2180fc521d',
}


def verify_weights():
    for path, digest in checks.items():
        assert sha(Path(path)) == digest, path
    manifest = {r['file']: r['sha256'] for r in read(old/'manifest.csv')}
    for panel in ('rep', 'transfer'):
        table = {r['arm']: r for r in read(root/panel/'weights.csv')}
        for arm in arms[1:]:
            row = table[arm]
            path = str(old/'ck'/f'{arm}.pt')
            assert row['path'] == path and row['sha256'] == manifest[path] == checks[path]
            if panel == 'transfer':
                assert row['early'] == row['late'] == arm
    return manifest


def verify_seed(folder, batch, manifest):
    s = int(batch['base']['seed'])
    noise = np.random.default_rng(100*s).random((520, 7))
    assert len({(r['task'], r['layout'], r['initial']) for r in batch.values()}) == 1
    for arm in arms:
        r = batch[arm]
        path = folder/'test'/f'{s}_{arm}.npz'
        assert sha(path) == r['sha256'], path
        if folder == old:
            assert manifest[str(path)] == r['sha256']
        with np.load(path, allow_pickle=False) as x:
            n, y = int(r['n']), int(r['ok'])
            assert 1 <= n <= 520 and y in (0, 1) and (y or n == 520)
            assert x['ids'].shape == (n, 7) and str(x['initial']) == r['initial']
            np.testing.assert_array_equal(x['u'], noise[:n])
            state = x['states'][0], x['imagesha'][0], x['pre'][0]
            assert hashlib.sha256(state[2][3:9].tobytes()).hexdigest() == r['layout']
            if arm == 'base':
                ref = state
            for a, b in zip(state, ref):
                np.testing.assert_array_equal(a, b)
            goals = x['post'][:, -2:].sum(1)
            reward = x['reward']
            assert len(goals) == len(reward) == n and int(r['goals']) == goals[-1]
            assert int(x['ok']) == y == int(goals[-1] == 2) == int(reward[-1] > 0)
            assert not (goals[:-1] == 2).any() and not (reward[:-1] > 0).any()
            hit = np.flatnonzero(goals >= 1)
            assert int(r['first']) == (int(hit[0])+1 if len(hit) else -1)


def summarize(records, n_transfer):
    summary, pairs = [], []
    for panel, sources, target in [('discovery', ['discovery'], [4, 4, 0]),
                                   ('rep', ['rep'], [4]*3), ('transfer', ['transfer'], [6]*3),
                                   ('repeat', ['rep', 'transfer'], [10]*3)]:
        groups = [[r for r in records if r['panel'] in sources and r['task'] == k] for k in range(3)]
        for label, ks in [('task0', [0]), ('task1', [1]), ('held_out_task', [2]),
                          ('source', [0, 1]), ('all', [0, 1, 2])]:
            if not all(target[k] for k in ks):
                continue
            full = all(len(groups[k]) == target[k] for k in ks)
            if not full and len(ks) > 1:
                continue
            rows = [r for k in ks for r in groups[k]]
            if not rows:
                continue
            meta = dict(panel=panel, group=label, group_complete=int(full), transfer_layouts=n_transfer)
            for a in arms:
                summary.append(dict(**meta, arm=a, n=len(rows), ok=sum(r[a] for r in rows),
                                    reached=sum(r[a+'_first'] > 0 for r in rows),
                                    capped_steps=sum(r[a+'_n'] for r in rows)))
            if not full:
                continue
            for a, b in [('opsd', 'sft'), ('opsd', 'base'), ('sft', 'base')]:
                diff = [[r[a]-r[b] for r in groups[k]] for k in ks]
                wins = ' '.join(str(r['seed']) for r in rows if r[a] > r[b])
                losses = ' '.join(str(r['seed']) for r in rows if r[a] < r[b])
                pairs.append(dict(**meta, arm=a, reference=b, **compare(diff),
                                  rescued=wins, damaged=losses,
                                  capped_step_diff=sum(r[a+'_n']-r[b+'_n'] for r in rows)))
    return summary, pairs


def main():
    manifest = verify_weights()
    src = root/'transfer/episodes.csv'
    snapshot = src.read_bytes()
    transfer = list(csv.DictReader(snapshot.decode().splitlines()))
    assert 0 < len(transfer) <= 126 and len(transfer) % 21 == 0
    records = []
    for panel, folder, rows, start, count, n in [
            ('discovery', old, read(old/'test.csv'), 92500, 4, 8),
            ('rep', root/'rep', read(root/'rep/episodes.csv'), 94100, 4, 12),
            ('transfer', root/'transfer', transfer, 96100, 6, len(transfer)//7)]:
        subset = [r for r in rows if r['arm'] in arms]
        assert len(subset) == 3*n
        for i in range(n):
            task, j = divmod(i, count)
            s = start+task*100+j
            batch = {r['arm']: r for r in subset if int(r['seed']) == s}
            assert set(batch) == set(arms) and int(batch['base']['task']) == task
            verify_seed(folder, batch, manifest)
            row = dict(panel=panel, task=task, seed=s, initial=batch['base']['initial'], layout=batch['base']['layout'])
            for a, r in batch.items():
                row[a] = int(r['ok'])
                row[a+'_first'] = int(r['first'])
                row[a+'_n'] = int(r['n'])
                row[a+'_sha'] = r['sha256']
            records.append(row)
    for key in ('seed', 'initial', 'layout'):
        assert len({r[key] for r in records}) == len(records), key
    summary, pairs = summarize(records, len(transfer)//7)
    out = root/'fixed_panel'/str(len(transfer))
    out.mkdir(parents=True, exist_ok=True)
    files = {**checks, str(src): hashlib.sha256(snapshot).hexdigest(),
             'fixed_panel.py': sha(Path(__file__)), 'verify.py': sha(root/'verify.py')}
    for name, data in [('inputs', [dict(file=k, sha256=v) for k, v in files.items()]),
                       ('layouts', records), ('summary', summary), ('pairs', pairs)]:
        p = out/f'{name}.csv'
        if p.exists():
            assert read(p) == [{k: str(v) for k, v in r.items()} for r in data], p
        else:
            save(p, data)
    print(out, 'verified', len(records)*3, 'rollouts including discovery')
    for r in pairs:
        if r['panel'] == 'repeat' and r['group'] in ('source', 'all'):
            print(r)


if __name__ == '__main__':
    main()
