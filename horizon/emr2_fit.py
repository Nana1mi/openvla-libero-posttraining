"""Train action-row residuals on on-policy pools with SRPO/GRPO objectives and scalable budgets."""
import argparse, hashlib, math, os, sys, time
from pathlib import Path
import numpy as np
import torch
from emr2_common import *

def history(post):
    """Order of the two goals from a successful trajectory (task 0: soup, sauce)."""
    assert post[-1].all()
    times = [int(np.flatnonzero(post[:, j] == 0)[-1] + 1) if (post[:, j] == 0).any() else 0 for j in (0, 1)]
    tie = [0, 1]
    order = sorted(tie, key=lambda j: times[j])
    return tie.index(order[0]), int(times[0] == times[1])

def mode(first, pre):
    assert not pre.all(1).any()
    return np.where(pre[:, first] == 1, 1 - first, first).astype(np.int8)

def group(y):
    y = np.asarray(y, dtype=float); assert len(y) in (2, 8) and np.isfinite(y).all()
    adv = (y - y.mean()) / (y.std(ddof=1) + 1e-6)
    out = []
    for j, c in enumerate(y):
        sib = next((i for i, v in enumerate(y) if v and i != j), -1)
        out.append((float(adv[j]), sib, int(c == 0 and sib >= 0)))
    return out

def build_routes(rows, reward_mode='binary'):
    # Rows must be ordered in contiguous same-seed groups, each group being a sampled group.
    out = []
    i = 0
    while i < len(rows):
        seed = rows[i]['seed']
        j = i
        while j < len(rows) and rows[j]['seed'] == seed:
            j += 1
        s = rows[i:j]
        assert len(s) in (2, 8), (seed, len(s))
        assert len({r['initial'] for r in s}) == 1
        assert [int(r['rep']) for r in s] == list(range(len(s)))
        ok = [int(r['ok']) for r in s]
        rewards = []
        hist = {}
        for jj, r in enumerate(s):
            assert sha(Path(r['file'])) == r['sha256']
            with np.load(r['file'], allow_pickle=False) as u:
                post = u['post']
                if ok[jj]:
                    hist[jj] = history(post)
                rewards.append(1.0 if ok[jj] else (0.5 * float(post[-1].sum()) if reward_mode == 'shaped' else 0.0))
        for jj, (adv, _, _) in enumerate(group(rewards)):
            r = s[jj]
            sib = next((i for i, v in enumerate(ok) if v and i != jj), -1)
            d = int(not ok[jj] and sib >= 0)
            first, tie = hist.get(sib, (-1, 0))
            out.append(dict(seed=r['seed'], rep=jj, n=int(r['n']), ok=ok[jj], wins=sum(ok), reward=rewards[jj], adv=adv,
                            available=int(sib >= 0), sibling=sib, first=first, tie=tie, sdpo=d, grpo=1 - d,
                            fallback=int(not ok[jj] and sib < 0), student=r['sha256'],
                            teacher=s[sib]['sha256'] if d else ''))
        i = j
    return out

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

def teacher_cache_dir(pool):
    return ROOT / 'cache' / pool.name

def prepare_teacher(pi, pool, rows, routes):
    cache = teacher_cache_dir(pool)
    cache.mkdir(parents=True, exist_ok=True)
    for q, r in zip(routes, rows):
        if not q['sdpo']:
            continue
        key = f"{q['seed']}_{q['rep']}"
        p = cache / (key + '.npz')
        if p.exists():
            with np.load(p, allow_pickle=False) as z:
                assert str(z['student']) == q['student'] and str(z['first']) == str(q['first'])
                assert z['h'].shape[1:] == (7, 4096) and z['z'].shape[1:] == (7, 256)
            continue
        with np.load(r['file'], allow_pickle=False) as z:
            images = z['rgb']; ids = z['ids']; pre = z['pre']; imagesha = z['imagesha']
        assert len(images) == q['n'] and len(ids) == q['n']
        assert np.array_equal(imagesha, [hashlib.sha256(a.tobytes()).hexdigest() for a in images])
        m = mode(int(q['first']), pre)
        t0 = time.monotonic()
        hh = np.empty((q['n'], 7, 4096), np.float16)
        zz = np.empty((q['n'], 7, 256), np.float32)
        for sub in (0, 1):
            idx = np.flatnonzero(m == sub)
            if len(idx):
                hh[idx], zz[idx] = features(pi, images[idx], ids[idx], TASK + '; next ' + PARTS[sub])
        tmp = p.with_suffix('.part.npz')
        np.savez(tmp, h=hh, z=zz, m=m, student=q['student'], first=q['first'], seconds=time.monotonic() - t0)
        tmp.replace(p)
        print('teacher cached', pool.name, key, q['n'], round(time.monotonic() - t0, 1), flush=True)

def load_dataset(pool, rows, routes, algo, device='cuda'):
    total = sum(q['n'] for q in routes) * 7
    def buf(*dims, dtype=torch.float32):
        return torch.zeros((total, *dims), device=device, dtype=dtype)
    x = dict(h=buf(4096, dtype=torch.float16), z=buf(256), behavior=buf(256),
             th=buf(4096, dtype=torch.float16), tz=buf(256),
             pz=buf(256, dtype=torch.float16), pmask=buf(dtype=torch.bool), pdist=buf(),
             adv=buf(), y=buf(dtype=torch.bool), avail=buf(dtype=torch.bool), ids=buf(dtype=torch.long))
    info = []; off = 0
    cache = teacher_cache_dir(pool)
    for r, q in zip(rows, routes):
        n = q['n']; sl = slice(off, off + n * 7); off += n * 7
        x['adv'][sl] = q['adv']; x['y'][sl] = bool(q['ok']); x['avail'][sl] = bool(q['available'])
        with np.load(r['file'], allow_pickle=False) as z:
            for k, f in [('h', 'hidden'), ('z', 'logits'), ('behavior', 'old')]:
                x[k][sl] = torch.from_numpy(z[f].reshape(-1, x[k].shape[1]))
            ids = z['ids']
            x['ids'][sl] = torch.from_numpy(ids.reshape(-1) - LO)
            if algo == 'srpo' and q['sdpo']:
                p = cache / f"{q['seed']}_{q['rep']}.npz"
                with np.load(p, allow_pickle=False) as t:
                    assert str(t['student']) == q['student']
                    h_arr = t['h']; z_arr = t['z']; m_arr = t['m']
                assert h_arr.shape[0] == n and z_arr.shape[0] == n
                assert h_arr.shape[1:] == (7, 4096) and z_arr.shape[1:] == (7, 256)
                assert np.isfinite(h_arr).all() and np.isfinite(z_arr).all()
                x['th'][sl] = torch.from_numpy(h_arr.reshape(-1, 4096))
                x['tz'][sl] = torch.from_numpy(z_arr.reshape(-1, 256))
                info.append(dict(seed=q['seed'], rep=q['rep'], student=q['student'], teacher=q['teacher'],
                                 frames=n, soup=int((m_arr == 0).sum()), sauce=int((m_arr == 1).sum())))
            if algo == 'peer' and q['sdpo']:
                p = ROOT / 'cache' / ('peer_' + pool.name) / f"{q['seed']}_{q['rep']}.npz"
                with np.load(p, allow_pickle=False) as t:
                    po = t['peer_old']; pm = t['matched']; pd = t['dist']
                assert po.shape == (n, 7, 256) and pm.shape == (n,)
                assert np.isfinite(po).all()
                m7 = torch.from_numpy(np.repeat(pm, 7))
                x['pmask'][sl] = m7
                x['pz'][sl] = torch.from_numpy(po.reshape(-1, 256))
                x['pdist'][sl] = torch.from_numpy(np.repeat(pd, 7))
                info.append(dict(seed=q['seed'], rep=q['rep'], student=q['student'], teacher=q['teacher'],
                                 frames=n, matched=int(pm.sum())))
    assert off == total
    return x, info

def masks(x, algo):
    y = x['y']; avail = x['avail']; off = torch.zeros_like(y)
    if algo == 'grpo':
        return off, ~off, off
    if algo == 'srpo':
        d = (~y) & avail
        return off, ~d, d
    assert algo == 'peer'
    failed_peer = (~y) & avail
    d = failed_peer & x['pmask']
    off = failed_peer & ~x['pmask']
    g = ~(d | off)
    return off, g, d

def js(p, q, k=100):
    q = q.detach(); idx = p.detach().topk(k, dim=-1).indices
    def compress(a):
        tail = a.scatter(1, idx, float('-inf')).logsumexp(1, keepdim=True)
        return torch.cat((a.gather(1, idx), tail), 1)
    a, b = compress(p), compress(q)
    m = torch.logaddexp(a, b) - math.log(2.)
    return .5 * ((a.exp() * (a - m)).sum(1) + (b.exp() * (b - m)).sum(1))

def pick(a, i):
    return a.gather(1, i[:, None]).squeeze(1)

def terms(p, old, ids, adv, q, weights, g, d):
    lp = pick(p, ids); ratio = (lp - pick(old, ids)).clamp(-20., 20.).exp()
    pg = -torch.minimum(ratio[g] * adv[g], ratio[g].clamp(.8, 1.28) * adv[g]).sum()
    kd = (js(p[d], q) * weights.detach() * ratio[d].detach().clamp_max(2.)).sum() if len(q) else lp.sum() * 0.
    return pg, kd

@torch.no_grad()
def teacher_terms(x, ema, d, weighted=True):
    q = (x['tz'][d].float() + x['th'][d].float() @ ema.T).log_softmax(-1)
    h = -(q.exp() * q).sum(1)
    w = (-h).exp() if weighted else torch.ones_like(h)
    if len(w):
        w = w / w.mean()
    return q, h, w

def train(args):
    pool = Path(args.pool)
    rows = read(pool / 'episodes.csv')
    assert rows == read(pool / 'checked.csv')
    assert all(sha(Path(r['file'])) == r['sha256'] for r in rows)
    start_path = weight_path(args.start)
    start_state = torch.load(start_path, map_location='cpu', weights_only=True)
    start_delta = start_state['delta']
    start_sha = sha(start_path)
    assert all(r['policy'] == start_sha for r in rows), 'pool policy does not match start weight'
    routes = build_routes(rows, args.reward_mode)
    outdir = ROOT / args.name
    outdir.mkdir(parents=True, exist_ok=True)
    fixed(outdir / 'routes.csv', routes)
    algo = args.algo
    need_teacher = algo == 'srpo' and any(q['sdpo'] for q in routes)
    if need_teacher:
        # check cache completeness before launching model
        cache = teacher_cache_dir(pool)
        missing = [q for q in routes if q['sdpo'] and not (cache / f"{q['seed']}_{q['rep']}.npz").exists()]
        if missing:
            assert os.environ['CUDA_VISIBLE_DEVICES'] == UUID, 'teacher cache missing; need GPU env'
            from online2_native import Logged
            pi = Logged()
            prepare_teacher(pi, pool, rows, routes)
            del pi
            torch.cuda.empty_cache()
    x, info = load_dataset(pool, rows, routes, algo)
    if info: fixed(outdir / 'teachers.csv', info)
    s, g, d = masks(x, algo)
    n = len(s)
    if algo == 'peer':
        assert int(s.sum() + g.sum() + d.sum()) == n
    else:
        assert int(g.sum() + d.sum()) == n and int(d.sum()) == 7 * sum(b['frames'] for b in info)
    effective = int(((g & x['adv'].ne(0)) | d).sum())
    start = start_state['delta'].to('cuda')
    w = start.clone().requires_grad_()
    ema = start_state.get('ema', start_state['delta']).to('cuda').clone()
    old = x['behavior'].log_softmax(-1)
    rec = x['z'] + x['h'].float() @ start.T
    err = float((rec - x['behavior']).abs().max()); assert err < 1e-4, err
    opt = torch.optim.AdamW([w], lr=args.lr, weight_decay=args.weight_decay)
    steps = args.steps; warmup = args.warmup; trace = []; t0 = time.monotonic()
    for i in range(1, steps + 1):
        lr = args.lr * (min(1., i / max(1, warmup)) if warmup else 1.)
        opt.param_groups[0]['lr'] = lr; opt.zero_grad(set_to_none=True)
        if algo == 'peer':
            q = x['pz'][d].float().log_softmax(-1)
            h = -(q.exp() * q).sum(1) if len(q) else q.new_zeros(0)
            wt = (-h).exp() if len(h) else h.new_zeros(0)
            if len(wt): wt = wt / wt.mean()
        else:
            q, h, wt = teacher_terms(x, ema, d, True)
        if len(wt): assert abs(float(wt.mean()) - 1) < 2e-6
        loss = torch.zeros(2, device='cuda'); off = 0; norm = 0.
        if effective:
            for k in range(0, n, 4096):
                sl = slice(k, min(k + 4096, n)); num = int(d[sl].sum()); sub = slice(off, off + num)
                p = (x['z'][sl] + x['h'][sl].float() @ w.T).log_softmax(-1)
                v = torch.stack(terms(p, old[sl], x['ids'][sl], x['adv'][sl], q[sub], wt[sub], g[sl], d[sl])) / n
                v.sum().backward(); loss += v.detach(); off += num
            assert off == len(wt)
            norm = float(torch.nn.utils.clip_grad_norm_([w], args.clip, error_if_nonfinite=True))
            opt.step()
            if algo == 'srpo':
                with torch.no_grad(): ema.mul_(.95).add_(w, alpha=.05)
        with torch.no_grad():
            p = (x['z'] + x['h'].float() @ w.T).log_softmax(-1)
            kl = float((old.exp() * (old - p)).sum(-1).mean())
            H = float(-(p.exp() * p).sum(-1).mean())
            assert math.isfinite(kl) and kl >= -1e-6
            trace.append(dict(label=args.name, step=i, lr=lr, grpo=int(g.sum()), sdpo=int(d.sum()), effective=effective,
                              tokens=n, pg=float(loss[0]), js=float(loss[1]), H=H, kl=kl,
                              teacher_H=float(h.mean()) if len(h) else '', weight=float(wt.mean()) if len(wt) else '',
                              ess=float(wt.sum() ** 2 / wt.square().sum()) if len(wt) else '', norm=norm,
                              update=float((w - start).norm()), total_norm=float(w.norm()),
                              ema_norm=float(ema.norm()), reconstruction=err, seconds=time.monotonic() - t0))
        if i % 10 == 0 or i == steps:
            print('step', i, 'kl', round(trace[-1]['kl'], 6), 'norm', round(trace[-1]['total_norm'], 4), flush=True)
        save_at = [int(x) for x in args.save_at.split(',') if x.strip()]
        if i in save_at:
            ck_name = args.name + '_s' + str(i)
            ck_state = dict(label=ck_name, parent=start_sha, delta=w.detach().cpu(), ema=ema.cpu().clone(),
                            optimizer=opt.state_dict(), step=i, algo=algo, pool=str(pool), start=args.start,
                            steps=i, lr=args.lr)
            write_weight(ck_name, ck_state)
            ckdir = ROOT / ck_name; ckdir.mkdir(parents=True, exist_ok=True)
            fixed(ckdir / 'trace.csv', trace)
            fixed(ckdir / 'routes.csv', routes)
            if info: fixed(ckdir / 'teachers.csv', info)
            fixed(ckdir / 'lineage.csv', [dict(name=ck_name, parent=start_sha, pool=str(pool), algo=algo, steps=i,
                  lr=args.lr, effective=effective, tokens=n, seconds=time.monotonic() - t0,
                  final_kl=trace[-1]['kl'], final_H=trace[-1]['H'], final_norm=trace[-1]['total_norm'])])
            print('saved checkpoint', ck_name, sha(weight_path(ck_name)), flush=True)
    fixed(outdir / 'trace.csv', trace)
    state = dict(label=args.name, parent=start_sha, delta=w.detach().cpu(), ema=ema.cpu(),
                 optimizer=opt.state_dict(), step=steps, algo=algo, pool=str(pool),
                 start=args.start, steps=steps, lr=args.lr)
    write_weight(args.name, state)
    lineage = dict(name=args.name, parent=start_sha, pool=str(pool), algo=algo, steps=steps, lr=args.lr,
                   effective=effective, tokens=n, seconds=time.monotonic() - t0,
                   final_kl=trace[-1]['kl'], final_H=trace[-1]['H'], final_norm=trace[-1]['total_norm'])
    fixed(outdir / 'lineage.csv', [lineage])
    print('saved', args.name, sha(weight_path(args.name)), lineage, flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pool', required=True); ap.add_argument('--start', required=True)
    ap.add_argument('--algo', choices=['grpo', 'srpo', 'peer'], required=True)
    ap.add_argument('--steps', type=int, required=True); ap.add_argument('--lr', type=float, default=5e-6)
    ap.add_argument('--warmup', type=int, default=10); ap.add_argument('--clip', type=float, default=1.)
    ap.add_argument('--weight-decay', type=float, default=.01); ap.add_argument('--name', required=True)
    ap.add_argument('--save-at', default='')
    ap.add_argument('--reward-mode', choices=['binary', 'shaped'], default='binary')
    args = ap.parse_args()
    train(args)

if __name__ == '__main__':
    main()
