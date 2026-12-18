"""GRPO update on one rollout pool produced by p1_roll.py (action-head residual, no teacher).

Usage: python -B -u horizon/p1_fit.py --roll A_r1 --start A_r0 --name A_r1 --steps 10 [--lr 5e-6]
"""
import argparse
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from p1_common import ROOT, ROLLS, sha, read, load_state, save_state, weight_path

FIT_FIELDS = ['step', 'lr', 'groups', 'all_fail', 'mixed', 'all_success', 'tokens', 'effective', 'adv_mean',
              'pg', 'kl', 'H', 'update', 'total_norm', 'grad_norm']


def load_pool(roll_dir):
    rows = read(Path(roll_dir) / 'episodes.csv')
    groups = defaultdict(list)
    for r in rows:
        groups[r['seed']].append(r)
    pool = []
    stats = dict(groups=0, all_fail=0, mixed=0, all_success=0)
    for seed in sorted(groups, key=int):
        s = sorted(groups[seed], key=lambda r: int(r['rep']))
        assert [int(r['rep']) for r in s] == list(range(len(s))), (seed, [r['rep'] for r in s])
        assert len(set(r['initial'] for r in s)) == 1, seed
        y = np.array([int(r['ok']) for r in s], dtype=float)
        w = int(y.sum())
        stats['groups'] += 1
        stats['all_fail'] += int(w == 0)
        stats['all_success'] += int(w == len(y))
        stats['mixed'] += int(0 < w < len(y))
        adv = (y - y.mean()) / (y.std(ddof=1) + 1e-6)
        for r, q in zip(s, adv):
            pool.append((r, float(q)))
    return pool, stats


def build_tensors(pool):
    total = sum(int(r['n']) * 7 for r, _ in pool)
    h = torch.empty((total, 4096), dtype=torch.float16)
    z = torch.empty((total, 256), dtype=torch.float32)
    old = torch.empty((total, 256), dtype=torch.float32)
    ids = torch.empty(total, dtype=torch.long)
    adv = torch.empty(total, dtype=torch.float32)
    off = 0
    for r, q in pool:
        assert sha(r['file']) == r['sha256'], r['file']
        n = int(r['n'])
        with np.load(r['file'], allow_pickle=False) as v:
            sl = slice(off, off + n * 7)
            h[sl] = torch.from_numpy(v['hidden'].reshape(-1, 4096).astype(np.float16))
            z[sl] = torch.from_numpy(v['logits'].reshape(-1, 256).astype(np.float32))
            old[sl] = torch.from_numpy(v['old'].reshape(-1, 256).astype(np.float32))
            ids[sl] = torch.from_numpy(v['ids'].reshape(-1).astype(np.int64) - 31744)
            adv[sl] = float(q)
        off += n * 7
    assert off == total
    return h, z, old, ids, adv


def train(args):
    torch.set_num_threads(4)
    roll = ROLLS / args.roll
    pool, gstats = load_pool(roll)
    h, z, old, ids, adv = build_tensors(pool)
    n = len(ids)
    effective = int((adv != 0).sum())
    if args.start == 'base':
        w0 = torch.zeros(256, 4096)
        parent = 'base'
        opt_state = None
        gstep = 0
    else:
        st = load_state(args.start)
        w0 = st['delta'].float()
        parent = sha(weight_path(args.start))
        opt_state = st.get('optimizer')
        gstep = int(st.get('step', 0))
    h, z, old, ids, adv = h.cuda(), z.cuda(), old.cuda(), ids.cuda(), adv.cuda()
    lp_old = old.log_softmax(-1).gather(1, ids[:, None]).squeeze(1)
    with torch.no_grad():
        rec = z + h.float() @ w0.cuda().float().T
        err = float((rec - old).abs().max())
        assert err < 1e-4, err
    w = w0.cuda().clone().requires_grad_(True)
    opt = torch.optim.AdamW([w], lr=args.lr, weight_decay=args.weight_decay)
    if opt_state is not None:
        opt.load_state_dict(opt_state)
    trace = []
    t0 = time.monotonic()
    for i in range(1, args.steps + 1):
        gstep += 1
        lr = args.lr * min(1.0, gstep / args.warmup) if args.warmup else args.lr
        opt.param_groups[0]['lr'] = lr
        opt.zero_grad(set_to_none=True)
        pg = 0.0
        for k in range(0, n, 4096):
            sl = slice(k, min(k + 4096, n))
            p = (z[sl] + h[sl].float() @ w.T).log_softmax(-1)
            lp = p.gather(1, ids[sl, None]).squeeze(1)
            ratio = (lp - lp_old[sl]).clamp(-20., 20.).exp()
            a = adv[sl]
            v = (-torch.minimum(ratio * a, ratio.clamp(0.8, 1.28) * a)).sum() / n
            v.backward()
            pg += float(v.detach())
        gn = float(torch.nn.utils.clip_grad_norm_([w], 1.0, error_if_nonfinite=True))
        opt.step()
        with torch.no_grad():
            kl = 0.0
            H = 0.0
            for k in range(0, n, 4096):
                sl = slice(k, min(k + 4096, n))
                p = (z[sl] + h[sl].float() @ w.T).log_softmax(-1)
                o = old[sl].log_softmax(-1)
                kl += float((o.exp() * (o - p)).sum())
                H += float(-(p.exp() * p).sum())
            kl /= n
            H /= n
        trace.append(dict(step=i, lr=f'{lr:.3e}', groups=str(gstats['groups']), all_fail=str(gstats['all_fail']),
                          mixed=str(gstats['mixed']), all_success=str(gstats['all_success']), tokens=str(n),
                          effective=str(effective), adv_mean=f'{float(adv.mean()):.6f}', pg=f'{pg:.6f}',
                          kl=f'{kl:.6f}', H=f'{H:.6f}', update=f'{float((w - w0.cuda()).norm()):.6f}',
                          total_norm=f'{float(w.norm()):.6f}', grad_norm=f'{gn:.4f}'))
        if i % 5 == 0 or i == args.steps:
            print('step', i, 'lr', f'{lr:.2e}', 'pg', f'{pg:.4f}', 'kl', f'{kl:.5f}', 'H', f'{H:.4f}',
                  'norm', f'{float(w.norm()):.4f}', 'sec', round(time.monotonic() - t0, 1), flush=True)
    state = dict(label=args.name, parent=parent, delta=w.detach().cpu(), ema=w.detach().cpu().clone(),
                 optimizer=opt.state_dict(), step=gstep, algo='grpo', roll=args.roll, lr=args.lr)
    s = save_state(args.name, state)
    outdir = ROOT / 'fit' / args.name
    from p1_common import write_csv
    write_csv(outdir / 'trace.csv', trace, FIT_FIELDS)
    print('saved', args.name, s, 'groups', gstats, 'effective', effective, 'of', n, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--roll', required=True)
    ap.add_argument('--start', default='base')
    ap.add_argument('--name', required=True)
    ap.add_argument('--steps', type=int, default=10)
    ap.add_argument('--lr', type=float, default=5e-6)
    ap.add_argument('--warmup', type=int, default=10)
    ap.add_argument('--weight-decay', type=float, default=0.01)
    args = ap.parse_args()
    train(args)


if __name__ == '__main__':
    main()
