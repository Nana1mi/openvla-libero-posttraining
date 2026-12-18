"""One-demonstration initializations (EM / SFT / EM-after-SFT) for one LIBERO task.

Usage:
  python -B -u horizon/p1_warm.py --demo outputs/demo_task8.npz --suite libero_10 --task 8 \
      --name EM10 --objective em --prefix self --steps 10
  python -B -u horizon/p1_warm.py ... --name SFT10 --objective ce --prefix expert --steps 10
  python -B -u horizon/p1_warm.py ... --name SFT10_EM10 --objective em --prefix self --start SFT10 --steps 10
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch

from p1_common import ROOT, LO, HI, quant, save_state, load_state, weight_path, sha, task_info, write_csv


def demo_images(demo):
    from PIL import Image
    with np.load(demo, allow_pickle=False) as z:
        images = z['agentview_rgb'][:-1]
        actions = z['actions'][1:]
    expert_ids = quant(actions)
    imgs = np.stack([np.asarray(Image.fromarray(im[::-1, ::-1]).resize((224, 224), Image.Resampling.LANCZOS))
                     for im in images])
    return imgs, expert_ids.astype(np.int64)


@torch.no_grad()
def sample_features(pi, images, w0=None):
    u = np.random.default_rng(95783).random((len(images), 7))
    chunks = []
    for i in range(0, len(images), 10):
        batch = images[i:i + 10]
        d = None if w0 is None else w0[None].expand(len(batch), -1, -1).contiguous()
        a, ids, stats, old, h, z = pi.act(batch, u[i:i + 10], delta=d)
        chunks.append((h, z, ids))
    h, z, ids = [np.concatenate(x) for x in zip(*chunks)]
    return h, z, ids


@torch.no_grad()
def features(pi, images, ids, prompt):
    p = pi.prompt(prompt)
    hs, zs = [], []
    for i in range(0, len(images), 10):
        pix = pi.pixels(images[i:i + 10])
        em = pi.embed(pix, p)
        prefix = pi.lm.model.embed_tokens(torch.as_tensor(ids[i:i + 10, :6].copy(), device='cuda', dtype=torch.long))
        h = pi.lm.model(inputs_embeds=torch.cat([em, prefix], 1), use_cache=False, return_dict=True).last_hidden_state[:, -7:]
        zs.append(pi.lm.lm_head(h)[:, :, LO:HI].float().cpu().numpy())
        hs.append(h.half().cpu().numpy())
    return np.concatenate(hs), np.concatenate(zs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--demo', required=True)
    ap.add_argument('--suite', default='libero_10')
    ap.add_argument('--task', type=int, required=True)
    ap.add_argument('--name', required=True)
    ap.add_argument('--objective', choices=['em', 'ce'], required=True)
    ap.add_argument('--prefix', choices=['self', 'expert'], required=True)
    ap.add_argument('--steps', type=int, required=True)
    ap.add_argument('--lr', type=float, default=2e-5)
    ap.add_argument('--start', default=None)
    args = ap.parse_args()
    assert torch.cuda.device_count() == 1
    from online2_native import Logged
    pi = Logged()
    info = task_info(args.suite, args.task)
    pi.ids = pi.prompt(info['language'])
    images, expert_ids = demo_images(args.demo)

    if args.start is None:
        w0 = torch.zeros(256, 4096, device='cuda')
        parent = 'base'
    else:
        st = load_state(args.start)
        w0 = st['delta'].float().cuda()
        parent = sha(weight_path(args.start))

    if args.prefix == 'self':
        h, z, own = sample_features(pi, images, w0 if args.start is not None else None)
        labels = None
    else:
        h, z = features(pi, images, expert_ids, info['language'])
        labels = torch.as_tensor(expert_ids[:, :] - LO, device='cuda').long() if args.objective == 'ce' else None
    h_t = torch.as_tensor(h, device='cuda').float()
    z_t = torch.as_tensor(z, device='cuda').float()
    if args.objective == 'ce':
        assert labels is not None and args.prefix == 'expert'
    old = z_t.log_softmax(-1)
    w = w0.clone().requires_grad_(True)
    opt = torch.optim.Adam([w], lr=args.lr)
    trace = []
    t0 = time.monotonic()
    for i in range(args.steps + 1):
        p = (z_t + h_t @ w.T).log_softmax(-1)
        loss = -(p.exp() * p).sum(-1).mean() if args.objective == 'em' else -p.gather(-1, labels[..., None]).mean()
        with torch.no_grad():
            kl = float((old.exp() * (old - p)).sum(-1).mean())
            H = float(-(p.exp() * p).sum(-1).mean())
            trace.append(dict(step=i, loss=f'{float(loss):.6f}', H=f'{H:.6f}', kl=f'{kl:.6f}',
                              update=f'{float((w - w0).norm()):.6f}', norm=f'{float(w.norm()):.6f}'))
            if i % 5 == 0 or i == args.steps:
                print('warm', args.name, i, 'loss', f'{float(loss):.5f}', 'H', f'{H:.5f}', 'kl', f'{kl:.5f}',
                      'norm', f'{float(w.norm()):.4f}', flush=True)
        if i < args.steps:
            opt.zero_grad(set_to_none=True)
            loss.backward()
            assert torch.isfinite(w.grad).all()
            opt.step()
    state = dict(label=args.name, parent=parent, delta=w.detach().cpu(), ema=w.detach().cpu().clone(),
                 optimizer=None, step=0, objective=args.objective, prefix=args.prefix, steps=args.steps, lr=args.lr)
    s = save_state(args.name, state)
    outdir = ROOT / 'warm' / args.name
    write_csv(outdir / 'trace.csv', trace, ['step', 'loss', 'H', 'kl', 'update', 'norm'])
    print('saved', args.name, s, 'sec', round(time.monotonic() - t0, 1), flush=True)


if __name__ == '__main__':
    main()
