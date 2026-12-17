"""CPU preprocessing: state-matched successful-peer targets for failure steps."""
import sys, time
from pathlib import Path
import numpy as np
from emr2_common import *

def build(pool, thresh=0.5):
    rows = read(pool / 'episodes.csv')
    outdir = ROOT / 'cache' / ('peer_' + pool.name)
    outdir.mkdir(parents=True, exist_ok=True)
    # group by contiguous seed
    groups = []; i = 0
    while i < len(rows):
        seed = rows[i]['seed']; j = i
        while j < len(rows) and rows[j]['seed'] == seed: j += 1
        groups.append(rows[i:j]); i = j
    summary = []
    for grp in groups:
        gseed = grp[0]['seed']
        ep = []
        for r in grp:
            with np.load(r['file'], allow_pickle=False) as z:
                ep.append(dict(rep=int(r['rep']), ok=int(r['ok']), states=z['states'], pre=z['pre'],
                               ids=z['ids'], old=z['old'], file=r['file'], n=len(z['states'])))
        succ = [e for e in ep if e['ok']]; fail = [e for e in ep if not e['ok']]
        if not succ or not fail:
            continue
        allq = np.concatenate([e['states'][:, 1:] for e in succ])
        mu = allq.mean(0); sd = allq.std(0); keep = sd > 0.02; sd = sd[keep]
        # pre-index success frames by goal pattern
        byp = {}
        for e in succ:
            q = ((e['states'][:, 1:][:, keep] - mu[keep]) / sd).astype(np.float32)
            for t in range(len(q)):
                byp.setdefault(tuple(e['pre'][t]), []).append((e['rep'], t, q[t], e))
        for pkey, items in byp.items():
            pass
        for e in fail:
            q = ((e['states'][:, 1:][:, keep] - mu[keep]) / sd).astype(np.float32)
            n = len(q)
            match_rep = np.full(n, -1, np.int32); match_t = np.full(n, -1, np.int32); dist = np.full(n, np.inf, np.float32)
            for pkey, items in byp.items():
                ts = [t for t in range(n) if tuple(e['pre'][t]) == pkey]
                if not ts: continue
                C = np.stack([it[2] for it in items]).astype(np.float32)
                Q = q[ts]
                d2 = (Q * Q).sum(1)[:, None] + (C * C).sum(1)[None, :] - 2 * (Q @ C.T)
                k = d2.argmin(1); dd = np.sqrt(np.maximum(d2[np.arange(len(ts)), k], 0) / C.shape[1])
                for ii, t in enumerate(ts):
                    if dd[ii] < dist[t]:
                        dist[t] = dd[ii]; match_rep[t] = items[k[ii]][0]; match_t[t] = items[k[ii]][1]
            # gather peer targets for all steps (pair logits/ids) using peer trajectory arrays
            peer_old = np.zeros((n, 7, 256), np.float16)
            peer_ids = np.zeros((n, 7), np.int16)
            matched = match_rep >= 0
            byrep = {e2['rep']: e2 for e2 in succ}
            for rep in np.unique(match_rep[matched]):
                tt = np.flatnonzero(match_rep == rep)
                pe = byrep[int(rep)]
                old = pe['old'][match_t[tt]]  # [k,7,256]
                peer_old[tt] = torch_clip_half(old)
                peer_ids[tt] = pe['ids'][match_t[tt]].astype(np.int16)
            use = matched & (dist <= thresh)
            key = f"{gseed}_{e['rep']}"
            p = outdir / (key + '.npz')
            tmp = p.with_suffix('.part.npz')
            np.savez(tmp, peer_old=peer_old, peer_ids=peer_ids, dist=dist, matched=use,
                     peer_rep=match_rep, peer_t=match_t, n=n)
            tmp.replace(p)
            summary.append(dict(seed=gseed, rep=str(e['rep']), n=n, matched=int(use.sum()), frac=float(use.mean()),
                                median_dist=float(np.median(dist))))
        print('layout', gseed, 'succ', len(succ), 'fail', len(fail), flush=True)
    fixed(ROOT / 'cache' / ('peer_' + pool.name + '_summary.csv'), summary)
    print('wrote', len(summary), 'targets to', outdir, flush=True)

def torch_clip_half(a):
    return np.clip(a, -30, 30).astype(np.float16)

if __name__ == '__main__':
    pool = Path(sys.argv[1])
    thresh = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
    build(pool, thresh)
