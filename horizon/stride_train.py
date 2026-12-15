"""CPU replay only. Contrast fixed-phase and block sampling against dense fits."""
from pathlib import Path
import numpy as np
import torch
from verify import read, save, sha
from risk_train import train

root = Path('horizon/stride_train')
source = Path('native/base_episodes.csv')
methods = ('dense', 'phase0', 'phase4', 'blocks')


def load(seed):
    rows = [r for r in read(source) if int(r['seed']) == seed]
    assert [int(r['rep']) for r in rows] == list(range(8))
    y = np.array([int(r['ok']) for r in rows], dtype=float)
    adv = (y-y.mean())/(y.std()+1e-8)
    for i, row in enumerate(rows):
        path = Path('native/traces')/f'base_{seed}_{i}.npz'
        assert sha(path) == row['sha256']
        with np.load(path, allow_pickle=False) as x:
            assert int(x['success']) == y[i] and len(x['ids']) == int(row['n'])
            yield dict(h=x['hidden'], z=x['logits'], ids=x['ids']), y[i], adv[i]


def data(method):
    rng = np.random.default_rng(271829)
    parts, picks = [], []
    for i, (d, y, a) in enumerate(load(83200)):
        n = len(d['ids'])
        if method == 'blocks':
            start = np.arange(0, n, 8)
            size = np.minimum(8, n-start)
            ix = start+rng.integers(size)
            w = size/(8*n)
        else:
            ix = np.arange(n) if method == 'dense' else np.arange(int(method[-1]), n, 8)
            w = np.full(len(ix), 1/(8*len(ix)))
        assert abs(w.sum()-.125) < 1e-8 and np.all(np.diff(ix) > 0)
        part = {k: v[ix] for k, v in d.items()}
        part.update(w=w, y=np.full(len(ix), y), grpo=np.full(len(ix), a))
        picks.extend(dict(rep=i, step=t, weight=q) for t, q in zip(ix, w))
        parts.append(part)
    return {k: torch.as_tensor(np.concatenate([p[k] for p in parts]), dtype=torch.float32)
            for k in parts[0]}, picks


def fit():
    index = root/'updates.csv'
    results = read(index) if index.exists() else []
    plan = [(m, a) for m in methods for a in ('sft', 'grpo')]
    assert [(r['method'], r['arm']) for r in results] == plan[:len(results)]
    for row in results:
        f = root/row['method']
        assert sha(f/(row['arm']+'.pt')) == row['sha256']
        assert sha(f/(row['arm']+'_trace.csv')) == row['trace'] and sha(f/'picks.csv') == row['selection']
    for m in methods:
        folder = root/m
        folder.mkdir(exist_ok=True)
        b, picks = data(m)
        sel = folder/'picks.csv'
        if sel.exists():
            assert read(sel) == [{k: str(v) for k, v in r.items()} for r in picks]
        else:
            save(sel, picks)
        for arm in ('sft', 'grpo'):
            if any(r['method'] == m and r['arm'] == arm for r in results):
                continue
            dst = folder/(arm+'.pt')
            assert not dst.exists() and not (folder/(arm+'_trace.csv')).exists()
            head, info = train(b, arm, folder)
            assert len(read(folder/(arm+'_trace.csv'))) == 65
            if m == 'dense':
                ref, = [r for r in read(Path('horizon/stride_audit/summary.csv'))
                        if r['seed'] == '83200' and r['arm'] == arm]
                np.testing.assert_allclose(info['initial_gradient'], float(ref['dense_norm']), rtol=2e-5)
            tmp = dst.with_suffix('.part')
            torch.save(head, tmp)
            tmp.replace(dst)
            info.update(method=m, sha256=sha(dst), selection=sha(sel), trace=sha(folder/(arm+'_trace.csv')))
            results.append(info)
            save(index, results)
            print('fitted', m, arm, info['frames'], info['kl'], info['seconds'], flush=True)
        del b
    return results


@torch.no_grad()
def evaluate(results):
    metrics = []
    for arm in ('sft', 'grpo'):
        heads = {}
        for r in results:
            if r['arm'] == arm:
                f = root/r['method']/(arm+'.pt')
                assert sha(f) == r['sha256']
                heads[r['method']] = torch.load(f, map_location='cpu', weights_only=True).double()
        for seed in range(83200, 83204):
            by_method = {m: [] for m in methods}
            for d, y, _ in load(seed):
                h = torch.from_numpy(d['h']).double()
                lp = torch.from_numpy(d['z']).double().log_softmax(-1)
                ref = (lp+h@heads['dense'].T).log_softmax(-1)
                for m, w in heads.items():
                    q = (lp+h@w.T).log_softmax(-1)
                    kl = lambda p: float((p.exp()*(p-q)).sum(-1).mean())
                    by_method[m].append([kl(lp), kl(ref), .5*float((ref.exp()-q.exp()).abs().sum(-1).mean())])
            for m, values in by_method.items():
                old, dense, tv = np.mean(values, axis=0)
                w, v = heads[m], heads['dense']
                cos = float((v*w).sum()/(v.norm()*w.norm()))
                if m == 'dense':
                    assert abs(dense) < 1e-10 and abs(cos-1.) < 1e-8 and tv == 0.
                    if seed == 83200:
                        assert abs(old-float(next(r['kl'] for r in results if r['method'] == m and r['arm'] == arm))) < 1e-6
                metrics.append(dict(seed=seed, role='train' if seed == 83200 else 'heldout_cache',
                                    method=m, arm=arm, weight_cosine=cos, old_kl=old, dense_kl=dense, dense_tv=tv))
    assert len(metrics) == 32
    save(root/'comparison.csv', metrics)
    print('verified', len(results), 'heads;', len(metrics), 'full-cache checks; no new rollouts')


if __name__ == '__main__':
    assert not torch.cuda.is_available()
    assert sha(source) == 'adc5b4a94ce8e26d1386aceb5eb27b715310d7966fcc9b00ff4846349d0fec06'
    root.mkdir(exist_ok=True)
    meta = dict(source=sha(source), script=sha(Path(__file__)), trainer=sha(Path('horizon/risk_train.py')))
    if (root/'inputs.csv').exists():
        assert read(root/'inputs.csv') == [meta]
    else:
        save(root/'inputs.csv', [meta])
    evaluate(fit())
