"""Phase 0 screening library for the frozen OpenVLA-7B LIBERO-10 base.

Screening only: no training, no teacher, no policy update.
Stages:
  greedy - official LIBERO-10 init states, greedy argmax decoding (OpenVLA protocol)
  sweep  - fresh seed layouts x {greedy, T=0.5, T=1.0, T=1.6}
  groups - fresh seed layouts x G=8 T=1.0 samples (all-fail group statistics)
  probe  - one full greedy episode + official predict_action check (smoke test)
"""
import csv
import hashlib
import os
import random
import time
from pathlib import Path

import numpy as np

ROOT = Path('horizon/p0')
CAP = 520
WAIT = 10
DUMMY = [0.0] * 6 + [-1.0]
BATCH = 12
SWEEP_BASE = 301000
GROUP_BASE = 305000
SWEEP_LAYOUTS = 12
GROUP_LAYOUTS = 12
GROUP_G = 8
TEMPS = ('greedy', '0.5', '1.0', '1.6')
PLAN_FIELDS = ['stage', 'task', 'layout', 'rep', 'temp', 'noise']
EP_FIELDS = ['stage', 'task', 'layout', 'rep', 'temp', 'noise', 'ok', 'n', 'first',
             'final_goals', 'ng', 'initial', 'file', 'sha256', 'seconds']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_csv(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp%d' % os.getpid())
    with open(tmp, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, '') for k in fields})
    tmp.replace(path)


def task_table():
    from libero.libero import benchmark, get_libero_path
    suite = benchmark.get_benchmark_dict()['libero_10']()
    rows = []
    for k in range(len(suite.tasks)):
        t = suite.get_task(k)
        bddl = os.path.join(get_libero_path('bddl_files'), t.problem_folder, t.bddl_file)
        assert os.path.exists(bddl), bddl
        rows.append(dict(task=str(k), name=t.name, language=t.language, bddl=bddl))
    return suite, rows


def plan_rows(stage, tasks):
    if stage == 'greedy':
        return [dict(stage='greedy', task=str(t), layout=str(i), rep='', temp='greedy', noise='')
                for t in tasks for i in range(50)]
    if stage == 'sweep':
        rows = []
        for t in tasks:
            for temp in TEMPS:
                for j in range(SWEEP_LAYOUTS):
                    seed = SWEEP_BASE + 100 * t + j
                    rows.append(dict(stage='sweep', task=str(t), layout=str(seed), rep='0',
                                     temp=temp, noise=str(100 * seed)))
        return rows
    if stage == 'groups':
        rows = []
        for t in tasks:
            for r in range(GROUP_G):
                for j in range(GROUP_LAYOUTS):
                    seed = GROUP_BASE + 100 * t + j
                    rows.append(dict(stage='groups', task=str(t), layout=str(seed), rep=str(r),
                                     temp='1.0', noise=str(100 * seed + r)))
        return rows
    raise ValueError(stage)


def key(r):
    return (r['stage'], r['task'], r['layout'], r['rep'], r['temp'])


def group_batches(rows):
    """Consecutive rows sharing (stage, task, temp, rep) are chunked to BATCH."""
    groups = []
    for r in rows:
        k = (r['stage'], r['task'], r['temp'], r['rep'])
        if groups and groups[-1][0] == k:
            groups[-1][1].append(r)
        else:
            groups.append((k, [r]))
    batches = []
    for _, rs in groups:
        for off in range(0, len(rs), BATCH):
            batches.append(rs[off:off + BATCH])
    return batches


def _imports():
    import torch
    from libero.libero.envs import OffScreenRenderEnv
    from policy import Native, decode, lo, hi, image
    return torch, OffScreenRenderEnv, Native, decode, lo, hi, image


def act_step(pi, pics, temp, u, lo, hi, decode):
    """One env step for a batch: greedy argmax (temp None) or u-based categorical at temperature temp."""
    import torch
    with torch.inference_mode():
        pix = pi.pixels(pics)
        emb = pi.embed(pix, pi.ids)
        past = None
        out_ids = []
        uu = None if u is None else torch.as_tensor(u, device='cuda', dtype=torch.float32)
        for j in range(7):
            ret = pi.lm.model(inputs_embeds=emb, past_key_values=past, use_cache=True, return_dict=True)
            past = ret.past_key_values
            z = ret.last_hidden_state[:, -1]
            logits = pi.lm.lm_head(z).float()
            m = logits[:, lo:hi]
            if temp is None:
                i = m.argmax(-1)
            else:
                lp = (m / temp).log_softmax(-1)
                i = (lp.exp().cumsum(-1) < uu[:, j, None]).sum(-1).clamp_max(255)
            out_ids.append(i + lo)
            emb = pi.lm.model.embed_tokens((i + lo)[:, None])
        ids = torch.stack(out_ids, 1).cpu().numpy()
        a = decode(ids, pi.stats)
        a[:, 6] = np.where(a[:, 6] > .5, -1, 1)
        return a, ids


def run_batch(pi, meta, jobs, suite, rawdir):
    torch, OffScreenRenderEnv, Native, decode, lo, hi, image = _imports()
    stage = jobs[0]['stage']
    task = int(jobs[0]['task'])
    temp_name = jobs[0]['temp']
    T = None if temp_name == 'greedy' else float(temp_name)
    m = meta[task]
    pi.ids = pi.prompt(m['language'])
    init_states = suite.get_task_init_states(task) if stage in ('greedy', 'probe', 'l90') else None

    envs, obs, goals, initials = [], [], [], []
    try:
        for j in jobs:
            e = OffScreenRenderEnv(bddl_file_name=m['bddl'], camera_names=['agentview'],
                                   camera_widths=256, camera_heights=256, hard_reset=True)
            if stage in ('greedy', 'probe', 'l90'):
                i = int(j['layout'])
                e.seed(0)
                e.reset()
                o = e.set_init_state(init_states[i])
                for _ in range(WAIT):
                    o, *_ = e.step(DUMMY)
            else:
                seed = int(j['layout'])
                random.seed(seed)
                np.random.seed(seed)
                e.seed(seed)
                e.reset()
                for _ in range(WAIT):
                    o, *_ = e.step(DUMMY)
            envs.append(e)
            obs.append(o)
            d = e.env
            goals.append(d.parsed_problem['goal_state'])
            h = hashlib.sha256()
            h.update(np.asarray(e.get_sim_state()).tobytes())
            h.update(np.asarray(o['agentview_image']).tobytes())
            initials.append(h.hexdigest())

        nz = len(jobs)
        u = (np.stack([np.random.default_rng(int(j['noise'])).random((CAP, 7)) for j in jobs]).astype(np.float32)
             if T is not None else None)
        hist = [dict(actions=[], ids=[], post=[], reward=[], states=[]) for _ in jobs]
        first = [-1] * nz
        ok = [0] * nz
        live = list(range(nz))
        t0 = time.monotonic()
        for t in range(CAP):
            if not live:
                break
            pics = [image(obs[i]) for i in live]
            uu = None if T is None else u[live, t]
            acts, ids = act_step(pi, pics, T, uu, lo, hi, decode)
            nxt = []
            for jj, i in enumerate(live):
                e = envs[i]
                pre_state = np.asarray(e.get_sim_state()).copy()
                obs[i], reward, done, info = e.step(acts[jj].tolist())
                good = int(e.check_success())
                d = e.env
                post = np.array([int(d._eval_predicate(g)) for g in goals[i]], dtype=np.int8)
                hist[i]['actions'].append(acts[jj].astype(np.float32))
                hist[i]['ids'].append(ids[jj].astype(np.uint16))
                hist[i]['post'].append(post)
                hist[i]['reward'].append(float(reward))
                hist[i]['states'].append(pre_state)
                if good:
                    ok[i] = 1
                    first[i] = t + 1
                elif t + 1 >= CAP:
                    ok[i] = 0
                else:
                    nxt.append(i)
            live = nxt
            if t % 50 == 0:
                print('roll', stage, 'task', task, 'temp', temp_name, 'rep', jobs[0]['rep'],
                      'step', t, 'live', len(live), 'sec', round(time.monotonic() - t0, 1), flush=True)
        assert not live
        elapsed = round(time.monotonic() - t0, 1)

        rows = []
        for i, j in enumerate(jobs):
            n = len(hist[i]['actions'])
            assert n == (first[i] if ok[i] else CAP), (stage, task, j, n, first[i], ok[i])
            if stage in ('greedy', 'probe', 'l90'):
                fn = 'task%02d_init%02d.npz' % (task, int(j['layout']))
            elif stage == 'sweep':
                fn = 'task%02d_s%s_T%s.npz' % (task, j['layout'], j['temp'])
            else:
                fn = 'task%02d_s%s_r%s.npz' % (task, j['layout'], j['rep'])
            path = rawdir / fn
            tmp = path.with_name(path.name + '.tmp')
            uu = u[i, :n] if u is not None else np.zeros((n, 7), np.float32)
            with open(tmp, 'wb') as f:
                np.savez(
                    f,
                    actions=np.stack(hist[i]['actions']).astype(np.float32),
                    ids=np.stack(hist[i]['ids']).astype(np.uint16),
                    post=np.stack(hist[i]['post']).astype(np.int8),
                    reward=np.asarray(hist[i]['reward'], dtype=np.float32),
                    states=np.stack(hist[i]['states']).astype(np.float64),
                    u=uu.astype(np.float32),
                    ok=np.int64(ok[i]), n=np.int64(n), task=np.int64(task),
                    layout=np.int64(j['layout']), rep=np.int64(int(j['rep']) if j['rep'] != '' else -1),
                    temp=np.float64(T if T is not None else -1.0),
                    noise=np.int64(int(j['noise']) if j['noise'] != '' else -1),
                    initial=str(initials[i]),
                )
            tmp.replace(path)
            last = [str(int(x)) for x in hist[i]['post'][-1]]
            rows.append(dict(stage=stage, task=str(task), layout=str(j['layout']), rep=j['rep'],
                             temp=temp_name, noise=j['noise'], ok=str(ok[i]), n=str(n),
                             first=str(first[i]), final_goals=''.join(last), ng=str(len(goals[i])),
                             initial=initials[i], file=str(path), sha256=sha(path),
                             seconds=str(elapsed)))
        return rows
    finally:
        for e in envs:
            e.close()


def _plan_tasks(stage, tasks):
    """Canonical task set for a stage plan; shard workers share the same plan."""
    if stage in ('greedy', 'sweep'):
        return list(range(10))
    if stage == 'groups':
        p = ROOT / 'groups_tasks.txt'
        if p.exists():
            return [int(x) for x in p.read_text().split()]
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(' '.join(str(t) for t in sorted(tasks)))
        return sorted(tasks)
    raise ValueError(stage)


def run(stage, tasks, limit_batches=None, out=None):
    import torch
    from policy import Native
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    suite, meta_rows = task_table()
    meta = {int(r['task']): r for r in meta_rows}
    outdir = ROOT / stage
    rawdir = outdir / 'raw'
    rawdir.mkdir(parents=True, exist_ok=True)
    plan = plan_rows(stage, _plan_tasks(stage, tasks))
    plan_path = outdir / 'plan.csv'
    if plan_path.exists():
        saved = read_csv(plan_path)
        assert [{k: r.get(k, '') for k in PLAN_FIELDS} for r in saved] == plan, 'plan mismatch'
    else:
        write_csv(plan_path, plan, PLAN_FIELDS)
    ep_path = outdir / ('episodes_%s.csv' % out if out else 'episodes.csv')
    done = read_csv(ep_path) if ep_path.exists() else []
    for r in done:
        assert sha(r['file']) == r['sha256'], r['file']
    done_keys = {key(r) for r in done}
    missing = [r for r in plan if key(r) not in done_keys]
    missing = [r for r in missing if int(r['task']) in tasks]
    print('plan', len(plan), 'done', len(done), 'missing_now', len(missing), flush=True)
    if not missing:
        return
    batches = group_batches(missing)
    if limit_batches is not None:
        batches = batches[:limit_batches]
    pi = Native()
    for bi, jobs in enumerate(batches):
        t0 = time.monotonic()
        rows = run_batch(pi, meta, jobs, suite, rawdir)
        done.extend(rows)
        write_csv(ep_path, done, EP_FIELDS)
        print('committed', stage, 'batch', bi + 1, '/', len(batches), 'rows', len(done),
              'sec', round(time.monotonic() - t0, 1), flush=True)
    print('stage complete', stage, len(done), flush=True)


def probe():
    """One greedy episode (task 0 init 0) plus official predict_action(do_sample=False) check."""
    import torch
    from policy import Native, decode, image
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    suite, meta_rows = task_table()
    meta = {int(r['task']): r for r in meta_rows}
    outdir = ROOT / 'probe'
    rawdir = outdir / 'raw'
    rawdir.mkdir(parents=True, exist_ok=True)
    pi = Native()
    task = 0
    pi.ids = pi.prompt(meta[task]['language'])
    row = dict(stage='probe', task='0', layout='0', rep='', temp='greedy', noise='')
    # official check on the first post-wait observation
    from libero.libero.envs import OffScreenRenderEnv
    e = OffScreenRenderEnv(bddl_file_name=meta[task]['bddl'], camera_names=['agentview'],
                           camera_widths=256, camera_heights=256, hard_reset=True)
    try:
        e.seed(0); e.reset()
        o = e.set_init_state(suite.get_task_init_states(task)[0])
        for _ in range(WAIT):
            o, *_ = e.step(DUMMY)
        im = image(o)
        with torch.inference_mode():
            pix = pi.pixels([im])
            ref = pi.model.predict_action(input_ids=pi.ids, pixel_values=pix,
                                          attention_mask=torch.ones_like(pi.ids),
                                          unnorm_key='libero_10', do_sample=False)
        a, ids = act_step(pi, [im], None, None, 31744, 32000, decode)
        err = float(np.max(np.abs(decode(ids, pi.stats) - ref)))
        print('official_check max err', err, 'ids', ids, 'ref', ref, flush=True)
        assert err < 1e-6
    finally:
        e.close()
    rows = run_batch(pi, meta, [row], suite, rawdir)
    write_csv(outdir / 'episodes.csv', rows, EP_FIELDS)
    print('probe', rows[0]['ok'], rows[0]['n'], rows[0]['first'], flush=True)
