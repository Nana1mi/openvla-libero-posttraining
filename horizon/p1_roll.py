"""Phase 1 rollouts for one LIBERO task with an action-head residual (256x4096).

Usage:
  python -B -u horizon/p1_roll.py --tag A_r1 --suite libero_90 --task 50 \
      --label A_r0 --seeds 411100-411107 --reps 8
  python -B -u horizon/p1_roll.py --tag A_eval --suite libero_90 --task 50 \
      --label A_r8 --seeds 421100-421123 --reps 1 --noise-offset 91 --eval

Pool mode saves hidden/logits/old/stats for GRPO training; --eval saves only outcome fields.
Writes horizon/p1/rolls/<tag>/{plan.csv,raw/*.npz,episodes.csv}.
"""
import argparse
import hashlib
import random
import time
from pathlib import Path

import numpy as np

from p1_common import (ROOT, ROLLS, CAP, WAIT, DUMMY, LO, HI, BATCH,
                       sha, read, write_csv, load_state, parse_seeds, task_info, weight_path)

PLAN_FIELDS = ['tag', 'seed', 'rep', 'noise']
EP_FIELDS = ['tag', 'seed', 'rep', 'noise', 'label', 'policy', 'ok', 'n', 'first', 'ng', 'final_goals',
             'initial', 'file', 'sha256', 'seconds']


def reset_seed(e, seed):
    random.seed(seed)
    np.random.seed(seed)
    e.seed(seed)
    e.reset()
    for _ in range(WAIT):
        o, *_ = e.step(DUMMY)
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--suite', default='libero_10')
    ap.add_argument('--task', type=int, required=True)
    ap.add_argument('--label', default='base')
    ap.add_argument('--seeds', required=True)
    ap.add_argument('--reps', type=int, default=1)
    ap.add_argument('--noise-offset', type=int, default=0)
    ap.add_argument('--temp', type=float, default=1.0)
    ap.add_argument('--eval', action='store_true')
    ap.add_argument('--limit-batches', type=int, default=None)
    a = ap.parse_args()

    import torch
    from libero.libero.envs import OffScreenRenderEnv
    from online2_native import Logged
    from policy import decode, image
    assert torch.cuda.device_count() == 1

    info = task_info(a.suite, a.task)
    outdir = ROLLS / a.tag
    rawdir = outdir / 'raw'
    rawdir.mkdir(parents=True, exist_ok=True)
    seeds = parse_seeds(a.seeds)
    plan = [dict(tag=a.tag, seed=str(s), rep=str(r), noise=str(100 * s + a.noise_offset + r))
            for s in seeds for r in range(a.reps)]
    plan_path = outdir / 'plan.csv'
    if plan_path.exists():
        got = read(plan_path)
        assert got == [{k: str(r[k]) for k in PLAN_FIELDS} for r in plan], 'plan mismatch'
    else:
        write_csv(plan_path, plan, PLAN_FIELDS)
    ep_path = outdir / 'episodes.csv'
    done = read(ep_path) if ep_path.exists() else []
    for r in done:
        assert sha(r['file']) == r['sha256'], r['file']
    donek = {(r['seed'], r['rep']) for r in done}
    missing = [r for r in plan if (r['seed'], r['rep']) not in donek]
    print('plan', len(plan), 'done', len(done), 'missing', len(missing), flush=True)
    if not missing:
        return
    batches = [missing[i:i + BATCH] for i in range(0, len(missing), BATCH)]
    if a.limit_batches is not None:
        batches = batches[:a.limit_batches]

    pi = Logged()
    pi.ids = pi.prompt(info['language'])
    if a.label == 'base':
        delta = None
        policy = 'base'
    else:
        st = load_state(a.label)
        delta = st['delta'].cuda().float()
        policy = sha(weight_path(a.label))

    for bi, jobs in enumerate(batches):
        envs, obs, goals, initials = [], [], [], []
        seen = {}
        t0 = time.monotonic()
        try:
            for j in jobs:
                e = OffScreenRenderEnv(bddl_file_name=info['bddl'], camera_names=['agentview'],
                                       camera_widths=256, camera_heights=256, hard_reset=True)
                o = reset_seed(e, int(j['seed']))
                envs.append(e)
                obs.append(o)
                d = e.env
                goals.append(d.parsed_problem['goal_state'])
                h = hashlib.sha256()
                h.update(np.asarray(e.get_sim_state()).tobytes())
                h.update(np.asarray(o['agentview_image']).tobytes())
                ini = h.hexdigest()
                initials.append(ini)
                assert seen.setdefault(j['seed'], ini) == ini, 'same seed gave different initial state'
            u = np.stack([np.random.default_rng(int(j['noise'])).random((CAP, 7)) for j in jobs]).astype(np.float32)
            hist = [dict(states=[], grip=[], pre=[], post=[], imagesha=[], actions=[], ids=[], stats=[],
                         logits=[], old=[], reward=[], hidden=[]) for _ in jobs]
            live = list(range(len(jobs)))
            first = [-1] * len(jobs)
            ok = [0] * len(jobs)
            delta_b = None if delta is None else delta.unsqueeze(0).expand(len(jobs), -1, -1).contiguous()
            for t in range(CAP):
                if not live:
                    break
                pics = [image(obs[i]) for i in live]
                tt = None if a.temp == 1.0 else torch.full((len(live),), float(a.temp), device='cuda', dtype=torch.float32)
                act, ids, stats, old, hid, base_logits = pi.act(
                    pics, u[live, t], temp=tt, delta=None if delta_b is None else delta_b[:len(live)])
                nxt = []
                for jj, i in enumerate(live):
                    e = envs[i]
                    g = e.robots[0].gripper.current_action.copy()
                    s = e.get_sim_state().copy()
                    d = e.env
                    pre = np.array([int(d._eval_predicate(q)) for q in goals[i]], dtype=np.int8)
                    obs[i], reward, _, _ = e.step(act[jj].tolist())
                    post = np.array([int(d._eval_predicate(q)) for q in goals[i]], dtype=np.int8)
                    good = int(e.check_success())
                    hist[i]['states'].append(s)
                    hist[i]['grip'].append(np.asarray(g, dtype=np.float32))
                    hist[i]['pre'].append(pre)
                    hist[i]['post'].append(post)
                    hist[i]['imagesha'].append(hashlib.sha256(pics[jj].tobytes()).hexdigest())
                    hist[i]['actions'].append(act[jj].astype(np.float32))
                    hist[i]['ids'].append(ids[jj].astype(np.uint16))
                    hist[i]['reward'].append(float(reward))
                    if not a.eval:
                        hist[i]['stats'].append(stats[jj].astype(np.float32))
                        hist[i]['logits'].append(base_logits[jj].astype(np.float32))
                        hist[i]['old'].append(old[jj].astype(np.float32))
                        hist[i]['hidden'].append(hid[jj].astype(np.float16))
                    if good:
                        ok[i] = 1
                        first[i] = t + 1
                    elif t + 1 >= CAP:
                        ok[i] = 0
                    else:
                        nxt.append(i)
                live = nxt
                if t % 100 == 0:
                    print('roll', a.tag, bi, t, len(live), round(time.monotonic() - t0, 1), flush=True)
            elapsed = round(time.monotonic() - t0, 1)
            rows = []
            for i, j in enumerate(jobs):
                n = len(hist[i]['ids'])
                assert n == (first[i] if ok[i] else CAP), (n, first[i], ok[i])
                fn = 's%s_r%s.npz' % (j['seed'], j['rep'])
                path = rawdir / fn
                tmp = path.with_name(path.name + '.tmp')
                data = dict(
                    states=np.stack(hist[i]['states']).astype(np.float64),
                    grip=np.stack(hist[i]['grip']).astype(np.float32),
                    pre=np.stack(hist[i]['pre']).astype(np.int8),
                    post=np.stack(hist[i]['post']).astype(np.int8),
                    imagesha=np.array(hist[i]['imagesha']),
                    actions=np.stack(hist[i]['actions']).astype(np.float32),
                    ids=np.stack(hist[i]['ids']).astype(np.uint16),
                    reward=np.asarray(hist[i]['reward'], dtype=np.float32),
                    u=u[i, :n].astype(np.float32),
                    ok=np.int64(ok[i]), n=np.int64(n), seed=np.int64(int(j['seed'])), rep=np.int64(int(j['rep'])),
                    noise=np.int64(int(j['noise'])), temp=np.float64(a.temp),
                    label=a.label, policy=policy, initial=initials[i],
                )
                if not a.eval:
                    data.update(
                        stats=np.stack(hist[i]['stats']).astype(np.float32),
                        logits=np.stack(hist[i]['logits']).astype(np.float32),
                        old=np.stack(hist[i]['old']).astype(np.float32),
                        hidden=np.stack(hist[i]['hidden']).astype(np.float16),
                    )
                with open(tmp, 'wb') as f:
                    np.savez(f, **data)
                tmp.replace(path)
                last = ''.join(str(int(x)) for x in hist[i]['post'][-1])
                rows.append(dict(tag=a.tag, seed=j['seed'], rep=j['rep'], noise=j['noise'], label=a.label,
                                 policy=policy, ok=str(ok[i]), n=str(n), first=str(first[i]),
                                 ng=str(len(goals[i])), final_goals=last, initial=initials[i],
                                 file=str(path), sha256=sha(path), seconds=str(elapsed)))
            done.extend(rows)
            write_csv(ep_path, done, EP_FIELDS)
            print('committed', a.tag, bi + 1, '/', len(batches), 'rows', len(done),
                  'ok', sum(int(r['ok']) for r in rows), 'sec', elapsed, flush=True)
        finally:
            for e in envs:
                e.close()


if __name__ == '__main__':
    main()
