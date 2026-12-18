"""Filtered behavior cloning on the successful rollouts of a Phase 1 pool (self-imitation).

Usage:
  python -B -u horizon/p1_bc.py --roll A_r1_pool --start base --name SI_r1 --steps 100 --lr 1e-5
Reads horizon/p1/rolls/<roll>/{episodes.csv,raw/*.npz}, takes ok==1 trajectories, optimizes
CE on their action tokens (action-head residual 256x4096), saves horizon/p1/weights/<name>.pt.
No reward weighting. Optional --all uses every rollout (diagnostic).
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch

from p1_common import ROLLS, ROOT, sha, read, load_state, save_state, weight_path, write_csv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--roll', required=True)
    ap.add_argument('--start', default='base')
    ap.add_argument('--name', required=True)
    ap.add_argument('--steps', type=int, default=100)
    ap.add_argument('--lr', type=float, default=1e-5)
    ap.add_argument('--all', action='store_true')
    ap.add_argument('--weight-decay', type=float, default=0.0)
    args = ap.parse_args()
    torch.set_num_threads(4)
    roll = ROLLS / args.roll
    rows = read(roll / 'episodes.csv')
    sel = rows if args.all else [r for r in rows if int(r['ok']) == 1]
    print('roll', args.roll, 'rows', len(rows), 'selected', len(sel), flush=True)
    assert sel, 'no selected trajectories'
    total = sum(int(r['n']) * 7 for r in sel)
    h = torch.empty((total, 4096), dtype=torch.float16)
    z = torch.empty((total, 256), dtype=torch.float32)
    ids = torch.empty(total, dtype=torch.long)
    off = 0
    for r in sel:
        assert sha(r['file']) == r['sha256'], r['file']
        n = int(r['n'])
        with np.load(r['file'], allow_pickle=False) as v:
            sl = slice(off, off + n * 7)
            h[sl] = torch.from_numpy(v['hidden'].reshape(-1, 4096).astype(np.float16))
            z[sl] = torch.from_numpy(v['logits'].reshape(-1, 256).astype(np.float32))
            ids[sl] = torch.from_numpy(v['ids'].reshape(-1).astype(np.int64) - 31744)
        off += n * 7
    assert off == total
    h, z, ids = h.cuda(), z.cuda(), ids.cuda()
    if args.start == 'base':
        w0 = torch.zeros(256, 4096)
        parent = 'base'
    else:
        w0 = load_state(args.start)['delta'].float()
        parent = sha(weight_path(args.start))
    w = w0.cuda().clone().requires_grad_(True)
    opt = torch.optim.AdamW([w], lr=args.lr, weight_decay=args.weight_decay)
    n = len(ids)
    trace = []
    t0 = time.monotonic()
    for i in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        loss = 0.0
        for k in range(0, n, 4096):
            sl = slice(k, min(k + 4096, n))
            p = (z[sl] + h[sl].float() @ w.T).log_softmax(-1)
            v = -p.gather(1, ids[sl, None]).squeeze(1).sum() / n
            v.backward()
            loss += float(v.detach())
        gn = float(torch.nn.utils.clip_grad_norm_([w], 1.0, error_if_nonfinite=True))
        opt.step()
        with torch.no_grad():
            kl = 0.0
            H = 0.0
            for k in range(0, n, 4096):
                sl = slice(k, min(k + 4096, n))
                p = (z[sl] + h[sl].float() @ w.T).log_softmax(-1)
                b0 = (z[sl] + (h[sl].float() @ w0.cuda().T if args.start != 'base' else 0)).log_softmax(-1)
                kl += float((b0.exp() * (b0 - p)).sum())
                H += float(-(p.exp() * p).sum())
            kl /= n
            H /= n
        trace.append(dict(step=i, loss=f'{loss:.6f}', kl=f'{kl:.6f}', H=f'{H:.6f}',
                          update=f'{float((w - w0.cuda()).norm()):.6f}', norm=f'{float(w.norm()):.6f}',
                          grad_norm=f'{gn:.4f}'))
        if i % 20 == 0 or i == args.steps:
            print('bc step', i, 'loss', round(loss, 5), 'kl', round(kl, 5), 'H', round(H, 4),
                  'norm', round(float(w.norm()), 4), 'sec', round(time.monotonic() - t0, 1), flush=True)
    state = dict(label=args.name, parent=parent, delta=w.detach().cpu(), ema=w.detach().cpu().clone(),
                 optimizer=None, step=0, algo='bc', roll=args.roll, lr=args.lr)
    s = save_state(args.name, state)
    write_csv(ROOT / 'bc' / args.name / 'trace.csv', trace,
              ['step', 'loss', 'kl', 'H', 'update', 'norm', 'grad_norm'])
    print('saved', args.name, s, 'n_traj', len(sel), 'tokens', n, flush=True)


if __name__ == '__main__':
    main()
