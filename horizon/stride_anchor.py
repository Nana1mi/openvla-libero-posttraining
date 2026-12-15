"""Fixed-subset first-order correction. No claim of SVRG unbiasedness after reuse."""
from pathlib import Path
import time
import torch
import numpy as np
from stride_train import data, load, root as prev, source
from verify import read, save, sha

root = Path('horizon/stride_anchor')


class Objective:
    def __init__(self, b, arm):
        self.old = b['z'].log_softmax(-1)
        self.w, self.h, self.arm = b['w'], b['h'], arm
        self.good, self.adv = b['y'], b['grpo'][:, None]
        self.idx = (b['ids'].long()-31744)[..., None]
        self.old_pick = self.old.gather(-1, self.idx).squeeze(-1)
        self.z = b['z']

    def __call__(self, delta):
        cur = (self.z+self.h@delta.T).log_softmax(-1)
        kl = (self.w*(self.old.exp()*(self.old-cur)).sum(-1).mean(1)).sum()
        pick = cur.gather(-1, self.idx).squeeze(-1)
        if self.arm == 'sft':
            weights = self.w*self.good
            loss = -(weights*pick.mean(1)).sum()/weights.sum()
        else:
            ratio = (pick-self.old_pick).exp()
            loss = -(self.w*torch.minimum(ratio*self.adv, ratio.clamp(.8, 1.2)*self.adv).mean(1)).sum()
        return loss+.1*kl, kl

    def initial(self):
        z = torch.zeros(256, 4096, requires_grad=True)
        grad, = torch.autograd.grad(self(z)[0], z)
        assert not grad.requires_grad and z.grad is None
        return grad.detach()


def fit(obj, full_grad, arm, method):
    t0 = time.monotonic()
    shift = full_grad-obj.initial()
    delta = torch.zeros_like(shift, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=1e-5)
    trace = []
    for step in range(64):
        loss, kl = obj(delta)
        corrected = loss+(shift*delta).sum()
        opt.zero_grad()
        corrected.backward()
        assert torch.isfinite(delta.grad).all()
        if not step:
            first = float((delta.grad-full_grad).norm()/full_grad.norm())
            assert first < 1e-6
        trace.append(dict(step=step, original=loss.item(), corrected=corrected.item(), kl=kl.item()))
        opt.step()
    with torch.no_grad():
        lo, hi = 0., 1.
        if obj(delta)[1] <= .006:
            lo = hi
        else:
            for _ in range(19):
                mid = (lo+hi)/2
                if obj(delta*mid)[1] > .006:
                    hi = mid
                else:
                    lo = mid
        out = delta*lo
        kl = float(obj(out)[1])
        assert 0 < kl <= .006001
    path = root/f'{arm}_{method}.pt'
    assert not path.exists()
    torch.save(out, path)
    save(path.with_suffix('.csv'), trace)
    return out, dict(arm=arm, method=method, first_relative_error=first, norm=float(out.norm()),
                     scale=lo, sample_kl=kl, seconds=time.monotonic()-t0, sha256=sha(path))


@torch.no_grad()
def compare(arm, heads):
    result = []
    ref = heads['dense']
    for seed in range(83200, 83204):
        metrics = {k: [] for k in heads}
        for d, _, _ in load(seed):
            lp = torch.from_numpy(d['z']).double().log_softmax(-1)
            h = torch.from_numpy(d['h']).double()
            q = (lp+h@ref.T).log_softmax(-1)
            for k, head in heads.items():
                p = (lp+h@head.T).log_softmax(-1)
                metrics[k].append([float((r.exp()*(r-p)).sum(-1).mean()) for r in (lp, q)])
        for k, values in metrics.items():
            head = heads[k]
            old, full = np.mean(values, axis=0)
            cos = float((ref*head).sum()/(ref.norm()*head.norm()))
            if k in ('dense', 'phase0', 'blocks'):
                r, = [v for v in read(prev/'comparison.csv') if v['arm'] == arm and v['method'] == k and int(v['seed']) == seed]
                np.testing.assert_allclose([old, full], [float(r['old_kl']), float(r['dense_kl'])], atol=1e-9)
            result.append(dict(seed=seed, arm=arm, method=k, old_kl=old, dense_kl=full, weight_cosine=cos))
    return result


def main():
    assert not torch.cuda.is_available()
    assert sha(prev/'updates.csv') == 'ea0a2296faafb085ff1ecf4dd86dfcfe4ed3a9f300eeb54d0ca5509a921a69b2'
    assert sha(prev/'comparison.csv') == '8a6fadddbbca78c23232ff1cf6dfb46040b9879fddcc0866e5ee38bb8f859060'
    assert sha(source) == read(prev/'inputs.csv')[0]['source']
    root.mkdir(exist_ok=False)
    updates, comparisons = [], []
    refs = {(r['arm'], r['method']): r for r in read(prev/'updates.csv')}
    for arm in ('sft', 'grpo'):
        heads = {}
        for m in ('dense', 'phase0', 'blocks'):
            p = prev/m/(arm+'.pt')
            row = refs[arm, m]
            assert sha(p) == row['sha256']
            heads[m] = torch.load(p, map_location='cpu', weights_only=True).double()
            start = time.monotonic()
            b, picks = data(m)
            assert read(prev/m/'picks.csv') == [{k: str(v) for k, v in r.items()} for r in picks]
            obj = Objective(b, arm)
            if m == 'dense':
                grad = obj.initial()
                np.testing.assert_allclose(float(grad.norm()), float(row['initial_gradient']), rtol=1e-5)
                cost = time.monotonic()-start
            else:
                head, info = fit(obj, grad, arm, m)
                heads[m+'_anchor'] = head.double()
                info['shared_dense_seconds'] = cost
                updates.append(info)
                save(root/'updates.csv', updates)
                print('anchored', info, flush=True)
            del b, obj
        comparisons.extend(compare(arm, heads))
        save(root/'comparison.csv', comparisons)
    assert len(comparisons) == 40 and len(updates) == 4
    print('verified anchors and uncorrected baselines')


if __name__ == '__main__':
    main()
