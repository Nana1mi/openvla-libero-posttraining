"""Independent binary-group and output-head checks for kitchen training."""
from pathlib import Path
import sys
import numpy as np
import torch
from verify import read, save, sha


def binary(y, n, successes):
    if not n:
        return 0.
    p = successes/n
    return (y-p)/(np.sqrt(p*(1-p))+1e-8)


@torch.no_grad()
def verify(n):
    assert n in (16, 32) and not torch.cuda.is_available()
    folder = Path('horizon/stage_controls')/str(n)
    meta, = read(folder/'inputs.csv')
    path = Path('horizon/event_sampling')/str(n)/'episodes.csv'
    assert sha(path) == meta['source'] and meta['code'] == sha(Path('horizon/stage_controls.py'))
    rows = read(path)
    signals = read(folder/'signals.csv')
    assert len(rows) == len(signals) == n and rows == read(Path('horizon/expand/episodes.csv'))[:n]
    heads = {}
    updates = read(folder/'updates.csv')
    for u in updates:
        m = u['method']
        p = Path(u['path'])
        assert p == folder/(m+'.pt') and sha(p) == u['sha256'] and m not in heads
        assert [int(t['step']) for t in read(folder/m/(u['arm']+'_trace.csv'))] == list(range(65))
        w = torch.load(p, map_location='cpu', weights_only=True).double()
        assert w.shape == (256, 4096) and torch.isfinite(w).all()
        assert abs(float(w.norm())-float(u['norm'])) < 1e-5
        heads[m] = w
    details, signs = [], []
    for r, signal in zip(rows, signals):
        assert all(signal[key] == r[key] for key in ('task', 'seed', 'rep', 'ok', 'first', 'frames'))
        group = [v for v in rows if v['seed'] == r['seed']]
        assert len(group) == 4 and len({v['initial'] for v in group}) == 1
        good = sum(int(v['ok']) for v in group)
        entered = sum(int(v['first']) > 0 for v in group)
        path = Path(r['file'])
        assert sha(path) == r['sha256']
        with np.load(path, allow_pickle=False) as x:
            y = int(x['post'][-1].all())
            hit = np.flatnonzero(x['post'][:, 1-int(r['task'])])
            t = int(hit[0])+1 if len(hit) else -1
            assert int(r['first']) == t and int(r['ok']) == y
            idx = x['idx']
            late = int((idx >= t).sum()) if t > 0 else 0
            assert int(signal['late']) == late and int(signal['early']) == len(idx)-late
            a = binary(y, 4, good)
            b = binary(int(t > 0), 4, entered)
            c = binary(y, entered, good) if t > 0 else 0.
            np.testing.assert_allclose([float(signal[k]) for k in ('adv','placement','closing')], [a,b,c], atol=1e-12)
            flips = int(a*b < 0)*(len(idx)-late)+int(a*c < 0)*late
            signs.append(dict(seed=r['seed'], rep=r['rep'], ok=y, first=t, opposite=flips))
            h = torch.from_numpy(x['hidden']).double()
            lp = torch.from_numpy(x['logits'][idx]).double().log_softmax(-1)
            for m, w in heads.items():
                pred = (lp+h@w.T).log_softmax(-1)
                loss = float((lp.exp()*(lp-pred)).sum(-1).mean())
                details.append(dict(seed=r['seed'], rep=r['rep'], method=m, kl=loss, frames=len(h)))
    phase, = [r for r in read(folder/'support.csv') if r['method'] == 'phase']
    assert sum(r['opposite'] for r in signs) == int(phase['opposite_to_terminal'])
    print('flips', [r for r in signs if r['opposite']])
    for u in updates:
        subset = [r for r in details if r['method'] == u['method']]
        value = np.mean([r['kl'] for r in subset])
        assert len(subset) == n and sum(r['frames'] for r in subset) == int(u['frames'])
        assert 0 < value <= .006001 and abs(value-float(u['kl'])) < 1e-6
        print(u['method'], value)
    save(folder/'verified.csv', details)
    save(folder/'signs.csv', signs)


if __name__ == '__main__':
    verify(int(sys.argv[1]))
