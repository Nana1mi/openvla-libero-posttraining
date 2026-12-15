"""Rescale the fixed fitted directions to the dense reference KL on 83200 only."""
from pathlib import Path
import numpy as np
import torch
from stride_train import load, root as prev, source
from stride_anchor import root
from verify import sha, read, save


def inputs(arm):
    heads = {}
    for folder, digest in [(prev, 'ea0a2296faafb085ff1ecf4dd86dfcfe4ed3a9f300eeb54d0ca5509a921a69b2'),
                           (root, 'b11ae2001d4151952b329331b007811c8e5b3e0787376a1a97a2304d9c1e4151')]:
        assert sha(folder/'updates.csv') == digest
        for row in read(folder/'updates.csv'):
            m = row['method']
            if row['arm'] != arm or m == 'phase4':
                continue
            path = folder/m/(arm+'.pt') if folder == prev else folder/f'{arm}_{m}.pt'
            assert sha(path) == row['sha256']
            key = m if folder == prev else m+'_anchor'
            heads[key] = torch.load(path, map_location='cpu', weights_only=True).double()
    assert len(heads) == 5
    return heads


def kl(p, q):
    return float((p.exp()*(p-q)).sum(-1).mean())


def scale(arm, head, target):
    chunks = []
    for d, _, _ in load(83200):
        p = torch.from_numpy(d['z']).double().log_softmax(-1)
        chunks.append((p, p.exp(), torch.from_numpy(d['h']).double()@head.T))
    def cost(r):
        return np.mean([float((prob*(p-(p+r*v).log_softmax(-1))).sum(-1).mean()) for p, prob, v in chunks])
    lo, hi = 0., 4.
    assert cost(hi) > target
    for _ in range(22):
        mid = (lo+hi)/2
        if cost(mid) > target:
            hi = mid
        else:
            lo = mid
    assert abs(cost(lo)-target) < 1e-7
    return lo


@torch.no_grad()
def main():
    assert not torch.cuda.is_available() and sha(source) == read(prev/'inputs.csv')[0]['source']
    assert sha(root/'comparison.csv') == 'a82e16fe859c3f9a6d42ecd060bca03c900666f71eedc5711048254dff931c07'
    dest = root/'matched.csv'
    assert not dest.exists()
    orig = {(r['arm'], r['method'], int(r['seed'])): r for r in read(root/'comparison.csv')}
    rows = []
    for arm in ('sft', 'grpo'):
        heads = inputs(arm)
        target = float(orig[arm, 'dense', 83200]['old_kl'])
        for m, w in heads.items():
            if m == 'dense':
                continue
            factor = scale(arm, w, target)
            for seed in range(83200, 83204):
                values = []
                for d, _, _ in load(seed):
                    p = torch.from_numpy(d['z']).double().log_softmax(-1)
                    h = torch.from_numpy(d['h']).double()
                    q = (p+h@heads['dense'].T).log_softmax(-1)
                    r = (p+factor*(h@w.T)).log_softmax(-1)
                    values.append([kl(p, r), kl(q, r), kl(r, q), float(.5*(q.exp()-r.exp()).abs().sum(-1).mean())])
                old, fwd, rev, tv = np.mean(values, axis=0)
                if seed == 83200:
                    assert abs(old-target) < 1e-7
                rows.append(dict(arm=arm, method=m, seed=seed, scale=factor, old_kl=old,
                                 dense_kl=fwd, reverse_kl=rev, tv=tv, unscaled=orig[arm, m, seed]['dense_kl']))
            print(arm, m, factor, 'train', rows[-4]['dense_kl'], 'heldout', np.mean([r['dense_kl'] for r in rows[-3:]]), flush=True)
    assert len(rows) == 32
    save(dest, rows)


if __name__ == '__main__':
    main()
