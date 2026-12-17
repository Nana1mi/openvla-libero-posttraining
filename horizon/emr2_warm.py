"""One-demonstration initializations: EM/SFT variants on self or expert prefixes."""
import argparse, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np
import torch
from emr2_common import *

@torch.no_grad()
def sample_features(pi, images):
    u = np.random.default_rng(95783).random((len(images), 7))
    chunks = []
    for i in range(0, len(images), 10):
        batch = images[i:i + 10]
        a, ids, stats, old, h, z = pi.act(batch, u[i:i + 10], delta=None)
        chunks.append((h, z, ids))
    h, z, ids = [np.concatenate(x) for x in zip(*chunks)]
    return h, z, ids

@torch.no_grad()
def features(pi, images, ids, prompt):
    p = pi.prompt(prompt); hs = []; zs = []
    for i in range(0, len(images), 10):
        pix = pi.pixels(images[i:i + 10])
        em = pi.embed(pix, p)
        prefix = pi.lm.model.embed_tokens(torch.as_tensor(ids[i:i + 10, :6].copy(), device='cuda', dtype=torch.long))
        h = pi.lm.model(inputs_embeds=torch.cat([em, prefix], 1), use_cache=False, return_dict=True).last_hidden_state[:, -7:]
        zs.append(pi.lm.lm_head(h)[:, :, LO:HI].float().cpu().numpy())
        hs.append(h.half().cpu().numpy())
    return np.concatenate(hs), np.concatenate(zs)

def demo_images():
    from PIL import Image
    assert sha(DEMO) == DEMO_SHA
    with np.load(DEMO, allow_pickle=False) as z:
        images = z['agentview_rgb'][:-1]
        actions = z['actions'][1:]
        expert_ids = quant(actions)
    assert len(images) == 387
    imgs = np.stack([np.asarray(Image.fromarray(im[::-1, ::-1]).resize((224, 224), Image.Resampling.LANCZOS)) for im in images])
    return imgs, expert_ids

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True)
    ap.add_argument('--objective', choices=['em', 'ce'], required=True)
    ap.add_argument('--prefix', choices=['self', 'expert'], required=True)
    ap.add_argument('--steps', type=int, required=True)
    ap.add_argument('--lr', type=float, default=2e-5)
    ap.add_argument('--weight-decay', type=float, default=0.0)
    args = ap.parse_args()
    assert os.environ['CUDA_VISIBLE_DEVICES'] == UUID
    from online2_native import Logged
    pi = Logged()
    images, expert_ids = demo_images()
    pi.ids = pi.prompt(TASK)
    if args.prefix == 'self':
        h, z, own = sample_features(pi, images)
    else:
        h, z = features(pi, images, expert_ids, TASK)
    h_t = torch.as_tensor(h, device='cuda').float()
    z_t = torch.as_tensor(z, device='cuda').float()
    labels = torch.as_tensor(expert_ids - LO, device='cuda').long() if args.objective == 'ce' else None
    if args.objective == 'ce' and args.prefix == 'self':
        raise ValueError('CE on self prefix is not a one-demonstration control; use expert')
    old = z_t.log_softmax(-1)
    w = torch.zeros(256, 4096, device='cuda', requires_grad=True)
    opt = torch.optim.Adam([w], lr=args.lr, weight_decay=args.weight_decay)
    trace = []; t0 = time.monotonic()
    for i in range(args.steps + 1):
        p = (z_t + h_t @ w.T).log_softmax(-1)
        loss = -(p.exp() * p).sum(-1).mean() if args.objective == 'em' else -p.gather(-1, labels[..., None]).mean()
        with torch.no_grad():
            kl = float((old.exp() * (old - p)).sum(-1).mean())
            H = float(-(p.exp() * p).sum(-1).mean())
            trace.append(dict(label=args.name, step=i, loss=float(loss), H=H, kl=kl, norm=float(w.norm()),
                              frames=len(images), seconds=time.monotonic() - t0))
            if i % 10 == 0 or i == args.steps:
                print('init', args.name, i, 'loss', round(float(loss), 5), 'H', round(H, 5), 'kl', round(kl, 6),
                      'norm', round(float(w.norm()), 4), flush=True)
        if i < args.steps:
            opt.zero_grad(set_to_none=True); loss.backward()
            assert torch.isfinite(w.grad).all()
            opt.step()
    outdir = ROOT / args.name
    outdir.mkdir(parents=True, exist_ok=True)
    fixed(outdir / 'trace.csv', trace)
    state = dict(label=args.name, parent=sha(weight_path('A')), delta=w.detach().cpu(), ema=w.detach().cpu().clone(),
                 step=0, objective=args.objective, prefix=args.prefix, steps=args.steps, lr=args.lr)
    write_weight(args.name, state)
    print('saved', args.name, sha(weight_path(args.name)), flush=True)

if __name__ == '__main__':
    main()
