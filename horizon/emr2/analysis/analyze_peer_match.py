"""CPU analysis of state-matched successful peers inside the one-shot training pools."""
import numpy as np, csv, sys
from pathlib import Path
root = Path(__file__).resolve().parents[2] / 'oneshot'

def rd(p):
    with open(p) as f: return list(csv.DictReader(f))

def load_ep(r):
    with np.load(r['file'], allow_pickle=False) as z:
        return dict(states=z['states'], actions=z['actions'], ids=z['ids'], pre=z['pre'], post=z['post'],
                    grip=z['grip'], n=len(z['actions']), ok=int(r['ok']), rep=int(r['rep']))

for pool in sys.argv[1:] or ['p1B']:
    rows = rd(root / pool / 'episodes.csv')
    by_seed = {}
    for r in rows: by_seed.setdefault(r['seed'], []).append(r)
    print('===', pool)
    for seed in sorted(by_seed):
        rr = by_seed[seed]
        eps = [load_ep(r) for r in rr]
        succ = [e for e in eps if e['ok']]; fail = [e for e in eps if not e['ok']]
        if not fail: continue
        # pool states for z-scoring; qpos=1:62, qvel=62:123
        allq = np.concatenate([e['states'][:, 1:] for e in succ])
        mu = allq.mean(0); sd = allq.std(0)
        keep = sd > 0.02
        sd = sd[keep]
        succ_frames = []
        for j, e in enumerate(succ):
            q = (e['states'][:, 1:][:, keep] - mu[keep]) / sd
            succ_frames.append((j, q, e))
        for e in fail:
            q = (e['states'][:, 1:][:, keep] - mu[keep]) / sd
            # subsample failure steps every 5
            ts = np.arange(0, e['n'], 5)
            dmin = np.full(len(ts), np.inf); match = np.zeros(len(ts), int); mt = np.zeros(len(ts), int)
            for j, qs, es in succ_frames:
                # distances [len(ts), len(qs)]
                d = ((q[ts, None, :] - qs[None, :, :]) ** 2).mean(-1)
                k = d.argmin(1)
                dd = d[np.arange(len(ts)), k]
                better = dd < dmin
                dmin[better] = dd[better]; match[better] = j; mt[better] = k[better]
            # compare all 122 and qpos-only separately? use all here
            # action agreement: peer action at matched frame vs failure action, and peer policy argmax? sampled ids
            pa = np.stack([succ_frames[match[i]][2]['actions'][mt[i]] for i in range(len(ts))])
            fa = e['actions'][ts]
            # policy token match for motion dims
            pids = np.stack([succ_frames[match[i]][2]['ids'][mt[i]] for i in range(len(ts))])
            fids = e['ids'][ts]
            tok = (pids == fids)[:, :6].mean()
            # action same sign grip
            gsame = ((pa[:, 6] > 0) == (fa[:, 6] > 0)).mean()
            # time difference distribution? not meaningful
            print('seed', seed, 'fail rep', e['rep'], 'n', e['n'], 'matched dist sqrt mean', round(float(np.sqrt(dmin.mean())), 3),
                  'dist quantiles', np.round(np.sqrt(np.quantile(dmin, [0.1, 0.5, 0.9])), 2).tolist(),
                  'tok_match_motion', round(float(tok), 3), 'grip_sign_match', round(float(gsame), 3),
                  'failure goals', e['post'][-1].tolist(), 'succ_peer_goals_at_match_mean', round(float(np.mean([succ_frames[match[i]][2]['post'][mt[i]].sum() for i in range(len(ts))])), 2))
