"""Independent float64 re-evaluation of tilt weights; match KL on training only."""
import os
from pathlib import Path
import numpy as np
import torch
from tilt import arms, small, root, inputs
from verify import read, save, sha

matches = {'ordered_at_latent': ('ordered','latent'), 'grpo_at_ordered': ('grpo','ordered')}
names = ['base', *arms, *matches]


def weights():
    for r in read(root/'source.csv'): assert sha(Path(r['file'])) == r['sha256']
    rows = read(root/'updates.csv'); assert [r['arm'] for r in rows] == arms
    heads = {}
    for r in rows:
        a = r['arm']; ck = root/f'{a}.pt'; trace = root/f'{a}_trace.csv'
        assert sha(ck) == r['sha256'] and sha(trace) == r['trace']
        assert [int(t['step']) for t in read(trace)] == list(range(65))
        h = torch.load(ck, map_location='cpu', weights_only=True)
        assert h.shape == (7 if a in small else 256,4096) and h.dtype == torch.float32
        assert h.numel() == int(r['params']) and torch.isfinite(h).all() and not h.requires_grad
        assert abs(h.norm().item()-float(r['norm'])) < 1e-6 and int(r['frames']) == 3330
        heads[a] = h
    return heads, {r['arm']:r for r in rows}


@torch.no_grad()
def verify():
    heads, rows = weights(); b = inputs(); h = b['h'].double(); z = b['z'].double()
    w = b['w'].double(); w /= w.sum(); idx = (b['ids'].long()-31744)[...,None]
    adv = b['adv'].double()[:,None]; y = b['y'].double(); old = z.log_softmax(-1); p = old.exp()
    def avg(x): return float(w @ x.mean(1))
    results = []; kls = {}
    for a in arms:
        theta = heads[a].double(); meta = rows[a]; trace = read(root/f'{a}_trace.csv')
        if a in small:
            v = (h*theta).sum(-1)*64/h.norm(dim=-1)
            order = np.random.default_rng(603291).permutation(256) if a=='permuted' else np.arange(256)
            f = p[...,order].cumsum(-1); left = torch.cat([torch.zeros_like(f[...,:1]), f[...,:-1]],-1)
            g = (f+left-1)[...,np.argsort(order)]
            def shift(scale): return (.6*(scale*v).tanh()[...,None]*g).log1p()
        else:
            diff = h @ theta.T
            def shift(scale): return (z+scale*diff).log_softmax(-1)-old
        def trust(scale): return -avg((p*shift(scale)).sum(-1))
        for scale,t in [(0.,trace[0]),(1/float(meta['scale']),trace[-1])]:
            change = shift(scale); ratio = change.gather(-1,idx).squeeze(-1).exp()
            if a=='latent': ratio = 1+.6*(scale*v).tanh()*(2*b['u'].double()-1)
            loss = -avg(torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv))
            if a=='sft': loss = -avg((old+change).gather(-1,idx).squeeze(-1)*y[:,None])/float(w@y)
            assert abs(loss-float(t['loss'])) < 2e-5 and abs(trust(scale)-float(t['trust'])) < 2e-5
        def report(name,s):
            change = shift(s); q = p*change.exp()
            assert (q.sum(-1)-1).abs().max() < 1e-10
            kl = trust(s); tv = avg(.5*abs(q-p).sum(-1)); assert 0<kl<=.006001
            kls[name] = kl
            if name==a:
                assert abs(kl-float(meta['kl'])) < 1e-6 and abs(tv-float(meta['tv'])) < 1e-6
            results.append(dict(arm=name, source=a, sha256=meta['sha256'], scale=s, kl=kl, tv=tv))
            print(name,s,kl,tv,flush=True)
        report(a,1.)
        for name,(src,other) in matches.items():
            if src != a: continue
            target = float(rows[other]['kl']); assert target < kls[a]
            lo,hi = 0.,1.
            for _ in range(21):
                mid = (lo+hi)/2
                if trust(mid) <= target: lo = mid
                else: hi = mid
            report(name,lo); assert abs(kls[name]-target) < 1e-7
    dest = root/'verified.csv'; results.sort(key=lambda r:names.index(r['arm']))
    if dest.exists(): assert read(dest)==[{k:str(v) for k,v in r.items()} for r in results]
    else: save(dest, results)
    print('verified tilt',sha(root/'updates.csv'),sha(dest))


if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1' and torch.get_num_threads()<=2
    verify()
