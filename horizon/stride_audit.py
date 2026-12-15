"""Exact first-update sampling error on complete historical trajectories; CPU only."""
from pathlib import Path
import numpy as np
from verify import read, save, sha


def block_error(h, score, entropy):
    n, d, _ = h.shape
    u, v = h.reshape(n*d, -1), score.reshape(n*d, -1)
    gram = ((u@u.T)*(v@v.T)).reshape(n, d, n, d).sum((1, 3))
    diag = gram.diagonal().clip(0)
    result = []
    for q in (np.ones(n), entropy, np.sqrt(diag)):
        prob = .1/n + .9*q/q.sum() if q.sum() else np.full(n, 1./n)
        assert np.isclose(prob.sum(), 1.) and prob.min() > 0
        result.append((diag/prob).sum()-gram.sum())
    assert min(result) > -1e-6 and result[2] <= result[0]+1e-6
    return np.maximum(0., result)


def test():
    rng = np.random.default_rng(286)
    for n in (1, 3, 8):
        h = rng.normal(size=(n, 7, 13))
        score = rng.normal(size=(n, 7, 11))
        entropy = rng.random(n)
        grad = np.stack([v.T@u for u, v in zip(h, score)])
        direct = []
        for q in (np.ones(n), entropy, np.sqrt((grad**2).sum((1, 2)))):
            prob = .1/n+.9*q/q.sum()
            direct.append(sum(p*((g/p-grad.sum(0))**2).sum() for g, p in zip(grad, prob)))
        np.testing.assert_allclose(block_error(h, score, entropy), direct, atol=1e-9)
        assert not block_error(h, score*0, entropy*0).any()
    print('exact check passed for singletons, short blocks, full blocks and zero gradients')


def compute(seed, rows):
    assert [int(r['rep']) for r in rows] == list(range(8)) and len({r['initial'] for r in rows}) == 1
    y = np.array([int(r['ok']) for r in rows], dtype=float)
    adv = (y-y.mean())/(y.std()+1e-8)
    masks = {'sft': y/y.sum(), 'grpo': adv/len(rows)}
    # Slot 8 is the full mean; slots 0..7 are means of each subsample independently.
    gradients = {m: np.zeros((9, 256, 4096)) for m in masks}
    mse = {m: np.zeros(3) for m in masks}
    frames = np.zeros(8, dtype=int)
    for i, r in enumerate(rows):
        p = Path('native/traces')/f'base_{seed}_{i}.npz'
        assert sha(p) == r['sha256'] and r['arm'] == 'base'
        with np.load(p, allow_pickle=False) as x:
            h = x['hidden'].astype(np.float64)
            z = x['logits'].astype(np.float64)
            ids = x['ids'].astype(int)-31744
            assert int(x['success']) == y[i] and int(r['n']) == len(h)
        n = len(h)
        assert h.shape == (n, 7, 4096) and z.shape == (n, 7, 256) and ids.shape == (n, 7)
        assert ids.min() >= 0 and ids.max() < 256 and n >= 8
        z -= z.max(-1, keepdims=True)
        lp = z-np.log(np.exp(z).sum(-1, keepdims=True))
        score = -np.exp(lp)
        entropy = (score*lp).sum((1, 2))
        score[np.arange(n)[:, None], np.arange(7), ids] += 1
        score /= 7
        errors = sum(block_error(h[t:t+8], score[t:t+8], entropy[t:t+8]) for t in range(0, n, 8))
        for m, w in masks.items():
            mse[m] += (w[i]/n)**2*errors
        for off in range(8):
            count = len(h[off::8])
            frames[off] += count
            g = score[off::8].reshape(-1, 256).T@h[off::8].reshape(-1, 4096)
            for m, w in masks.items():
                gradients[m][off] += (w[i]/count)*g
                gradients[m][8] += (w[i]/n)*g
    summary, details = [], []
    for m, buf in gradients.items():
        data = buf.reshape(9, -1)
        gram = data@data.T
        ref = gram[8, 8]
        if not ref:
            assert m == 'grpo' and y.min() == y.max() and not buf.any()
            print(seed, 'all equal, no GRPO gradient')
            continue
        cosine = gram[:8, 8]/np.sqrt(ref*gram.diagonal()[:8])
        err = (gram.diagonal()[:8]+ref-2*gram[:8, 8])/ref
        bias = ((data[:8].mean(0)-data[8])**2).sum()/ref
        assert min(err) >= 0 and bias <= err.mean()+1e-8
        for t in range(8):
            details.append(dict(seed=seed, arm=m, offset=t, frames=frames[t], cosine=cosine[t], relative_sq=err[t]))
        uniform, ent, norm = mse[m]/ref
        row = dict(seed=seed, arm=m, successes=int(y.sum()), dense_frames=frames.sum(),
                   retained=frames[0], dense_norm=np.sqrt(ref), cos0=cosine[0], mean_cos=cosine.mean(),
                   min_cos=cosine.min(), max_cos=cosine.max(), error0=err[0],
                   phase_mse=err.mean(), phase_bias_sq=bias, block_uniform=uniform,
                   block_entropy=ent, block_norm=norm)
        summary.append(row)
        print(seed, m, 'cos0 cosMean MSE0 phase uniform entropy scoreNorm',
              np.round([cosine[0], cosine.mean(), err[0], err.mean(), uniform, ent, norm], 4), flush=True)
    return summary, details


if __name__ == '__main__':
    test()
    source = Path('native/base_episodes.csv')
    assert sha(source) == 'adc5b4a94ce8e26d1386aceb5eb27b715310d7966fcc9b00ff4846349d0fec06'
    folder = Path('horizon/stride_audit')
    folder.mkdir(exist_ok=True)
    rows = read(source)
    summary, details = [], []
    for seed in range(83200, 83204):
        s, d = compute(seed, [r for r in rows if int(r['seed']) == seed])
        summary.extend(s)
        details.extend(d)
    assert len(summary) == 7 and len(details) == 56
    for name, data in [('summary', summary), ('offsets', details)]:
        dest = folder/f'{name}.csv'
        assert not dest.exists(), dest
        save(dest, data)
