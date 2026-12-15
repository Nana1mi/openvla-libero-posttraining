"""Learn a bounded conditional distortion of inverse-CDF sampling on a frozen policy."""
import os, sys, time
from pathlib import Path
import numpy as np
import torch
from branch_train import train
from full_groups import prepare, full_episode
from verify import read, save, sha

root = Path('horizon/tilt')
source = Path('horizon/expand/episodes.csv')
manifest = 'c16b1d7b5bbc901da54eb67d0e230ebfcdb7afa4b2eec3cc0eb57d631e403794'
small = ['ordered', 'permuted', 'latent']
arms = small + ['grpo', 'sft']
order = torch.from_numpy(np.random.default_rng(603291).permutation(256)).long()


def slope(p, perm=False):
    if perm:
        idx = order.to(p.device)
        return slope(p[..., idx])[..., idx.argsort()]
    return 2*p.cumsum(-1)-p-1


def features(h):
    return h/h.square().mean(-1, keepdim=True).sqrt().clamp_min(1e-8)


def inputs():
    assert sha(source) == manifest
    def load(row, k, s, j):
        d = full_episode(row, k, s, j)
        with np.load(row['file'], allow_pickle=False) as x:
            d['u'] = x['u'][x['idx']]
        return d
    data, _ = prepare(read(source), 4, load)
    assert len(data['w']) == 3330 and len(set(data['traj'])) == 64
    b = {k: torch.as_tensor(v, dtype=torch.float32) for k, v in data.items()}
    p = b['z'].double().softmax(-1)
    idx = (b['ids'].long()-31744)[..., None]
    end = p.cumsum(-1).gather(-1, idx).squeeze(-1)
    start = end-p.gather(-1, idx).squeeze(-1)
    u = torch.from_numpy(data['u'])
    assert ((start-2e-6 <= u) & (u <= end+2e-6)).all()
    print('logged draws', u.numel(), 'max outside', float(torch.maximum(start-u, u-end).clamp_min(0).max()))
    for perm in (False, True):
        g = slope(p, perm)
        assert (g.abs() <= 1+1e-12).all() and (p*g).sum(-1).abs().max() < 1e-12
        # E[g(a)^2] + E[Var(2U-1 | a)] = Var(2U-1).
        assert ((p*g.square()).sum(-1)+(p**3).sum(-1)/3-1/3).abs().max() < 1e-12
        if not perm:
            torch.testing.assert_close(g.gather(-1, idx).squeeze(-1), start+end-1)
            f = p.cumsum(-1)
            torch.testing.assert_close((p*(1+.6*g)).cumsum(-1), f+.6*(f.square()-f))
    print('within-bin fraction of latent slope variance', (p**3).sum(-1).mean(0).tolist())
    return b


def fit(b, arm):
    start = time.monotonic()
    h, p = features(b['h']), b['z'].softmax(-1)
    theta = torch.zeros(7, 4096, requires_grad=True)
    opt = torch.optim.Adam([theta], lr=1e-4)
    w, adv = b['w'], b['adv'][:, None]
    g = slope(p, arm == 'permuted')
    observed = g.gather(-1, (b['ids'].long()-31744)[..., None]).squeeze(-1)
    if arm == 'latent':
        observed = 2*b['u']-1
    def avg(v): return w @ v.mean(1)
    def predict(scale):
        alpha = .6*torch.tanh(scale*(h*theta).sum(-1))
        shift = alpha[..., None]*g
        kl = -avg((p*shift.log1p()).sum(-1))
        return 1+alpha*observed, kl, shift
    trace = []
    for i in range(65):
        r, kl, _ = predict(1.)
        loss = -avg(torch.minimum(r*adv, r.clamp(.8, 1.2)*adv))
        assert torch.isfinite(loss+.1*kl)
        trace.append(dict(arm=arm, step=i, loss=loss.item(), trust=kl.item(), norm=theta.norm().item()))
        if i == 64: break
        opt.zero_grad(); (loss+.1*kl).backward()
        if i == 0:
            analytic = -.6*(h*(w[:, None]*adv*observed)[..., None]).sum(0)/7
            assert float(analytic.norm()) > 1e-7
            torch.testing.assert_close(theta.grad, analytic, rtol=1e-4, atol=1e-8)
        opt.step()
    with torch.no_grad():
        lo, hi = 0., 1.
        if predict(hi)[1] <= .006: lo = 1.
        else:
            for _ in range(19):
                mid = (lo+hi)/2
                if predict(mid)[1] > .006: hi = mid
                else: lo = mid
        _, kl, shift = predict(lo)
        assert 0 < kl <= .006001 and shift.abs().max() <= .600001
        head = theta*lo
        save(root/f'{arm}_trace.csv', trace)
        row = dict(arm=arm, frames=len(w), steps=64, kl=kl.item(), norm=head.norm().item(), scale=lo,
                   tv=avg(.5*(p*shift.abs()).sum(-1)).item(), seconds=time.monotonic()-start)
        print('trained', row, flush=True)
        return head, row


def run():
    assert os.environ['CUDA_VISIBLE_DEVICES'] == '-1' and torch.get_num_threads() <= 2
    b = inputs()
    if sys.argv[1:] == ['--check']: return
    assert sys.argv[1:] == ['--fit']
    root.mkdir(exist_ok=True)
    files = [Path(__file__), source]+[root.parent/f'{s}.py' for s in ('branch_train','full_groups','expand','verify')]
    meta = [dict(file=str(p), sha256=sha(p)) for p in files]
    index = root/'source.csv'
    if index.exists(): assert read(index) == meta
    else: save(index, meta)
    dest = root/'updates.csv'
    rows = read(dest) if dest.exists() else []
    assert [r['arm'] for r in rows] == arms[:len(rows)]
    for j, a in enumerate(arms):
        ck, trace = root/f'{a}.pt', root/f'{a}_trace.csv'
        if j < len(rows):
            assert sha(ck) == rows[j]['sha256'] and sha(trace) == rows[j]['trace']
            continue
        assert not ck.exists() and not trace.exists()
        h, row = fit(b, a) if a in small else train(b, {}, a, root)
        tmp = ck.with_suffix('.part'); torch.save(h, tmp); tmp.replace(ck)
        rows.append(dict(**row, params=h.numel(), sha256=sha(ck), trace=sha(trace)))
        save(dest, rows)
    print('finished tilt', len(rows), sha(dest))


if __name__ == '__main__': run()
