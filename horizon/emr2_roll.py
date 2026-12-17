"""Rollout and CPU audit for EMR2 plans. Usage: --run TAG | --audit TAG | --blind TAG."""
import os, sys, time, math, hashlib, subprocess
from pathlib import Path
import numpy as np
import torch
from emr2_common import *

def spec(tag):
    rows = [r for r in read(ROOT / 'plan.csv') if r['tag'] == tag]
    assert rows, tag
    labels = {r['label'] for r in rows}
    stages = {r['stage'] for r in rows}
    assert len(labels) == 1 and len(stages) == 1, (labels, stages)
    label = labels.pop(); stage = stages.pop()
    batch = 8 if stage == 'pool' else 12
    return rows, label, stage, batch

def inspect(path, row, label, policy, w):
    with np.load(path, allow_pickle=False) as z:
        assert all(str(z[k]) == v for k, v in row.items()), (path, row)
        assert str(z['label']) == label and str(z['policy']) == policy
        n = len(z['ids']); ok = int(z['ok']); post = z['post']; pre = z['pre']
        assert 0 < n <= CAP and (ok or n == CAP) and ok == int(post[-1].all()) == int(z['reward'][-1] > 0)
        assert not post[:-1].all(1).any() and not pre[0].any() and np.array_equal(pre[1:], post[:-1])
        assert (z['reward'][:-1] <= 0).all() and post.shape == pre.shape == (n, 2)
        assert np.array_equal(z['u'], np.random.default_rng(int(row['noise'])).random((n, 7)))
        assert z['hidden'].shape == (n, 7, 4096) and z['logits'].shape == z['old'].shape == (n, 7, 256)
        assert np.isfinite(z['states']).all() and len(z['states']) == n
        stride = 1 if row['stage'] == 'pool' else 8
        ix = np.arange(0, n, stride)
        assert np.array_equal(z['imagesha'][ix], [hashlib.sha256(a.tobytes()).hexdigest() for a in z['rgb']])
        rec = torch.from_numpy(z['logits']).reshape(-1, 256) + torch.from_numpy(z['hidden']).float().reshape(-1, 4096) @ w.T
        old = torch.from_numpy(z['old']).reshape(-1, 256)
        err = float((rec - old).abs().max()); assert err < 1e-4, err
        a = torch.from_numpy(z['logits']).reshape(-1, 256).log_softmax(-1)
        b = old.log_softmax(-1)
        H = float(-(b.exp() * b).sum(-1).mean())
        kl = float((a.exp() * (a - b)).sum(-1).mean())
        assert math.isfinite(kl) and kl >= -1e-6
        from draw_check import commands
        from online2_common import fp32
        out = dict(row)
        out.update(label=label, policy=policy,
                   initial=str(z['start']), image=str(z['imagesha'][0]), n=n, ok=ok, file=str(path),
                   sha256=sha(path), reconstruction=err, cmd_error=commands(z['ids'], z['actions']),
                   H=H, kl=kl)
        out.update(fp32(z['old'], z['ids'], z['u'], z['stats']))
        return out

def audit(tag, blind=False):
    assert os.environ['CUDA_VISIBLE_DEVICES'] == '-1'
    torch.set_num_threads(1)
    plan, label, stage, batch = spec(tag)
    folder = ROOT / tag
    w = load_delta(label)
    policy = sha(weight_path(label))
    rows = []; seen = {}
    for off in range(0, len(plan), batch):
        block = folder / ('block%02d' % off)
        if blind and not block.exists(): break
        files = [block / (r['seed'] + '_' + r['rep'] + '.npz') for r in plan[off:off + batch]]
        assert set(block.glob('*.npz')) == set(files), (tag, off)
        for f, r in zip(files, plan[off:off + batch]):
            q = inspect(f, r, label, policy, w)
            assert seen.setdefault(r['seed'], q['image']) == q['image']
            rows.append(q)
    assert len(seen) == len({q['start'] for q in rows})
    if blind:
        print('blind verified', tag, len(rows), sum(int(q['boundary']) for q in rows)); return
    assert len(rows) == len(plan), (len(rows), len(plan))
    fixed(folder / 'episodes.csv', rows)
    fixed(folder / 'checked.csv', rows)
    print('verified draws', tag, len(rows), 'boundaries', sum(int(q['boundary']) for q in rows))

def roll(pi, tag):
    assert os.environ['CUDA_VISIBLE_DEVICES'] == UUID
    from collect import OffScreenRenderEnv, reset, image, digest
    plan, label, stage, batch = spec(tag)
    folder = ROOT / tag; folder.mkdir(parents=True, exist_ok=True)
    w = load_delta(label)
    policy = sha(weight_path(label))
    if (folder / 'checked.csv').exists():
        assert read(folder / 'checked.csv') == read(folder / 'episodes.csv') and len(read(folder / 'checked.csv')) == len(plan)
        assert all(q['policy'] == policy for q in read(folder / 'checked.csv'))
        return
    delta = w.cuda().repeat(batch, 1, 1)
    pi.ids = pi.prompt(TASK)
    stride = 1 if stage == 'pool' else 8
    for off in range(0, len(plan), batch):
        block = folder / ('block%02d' % off)
        if block.exists(): continue
        tmp = folder / ('block%02d.partial' % off)
        assert not tmp.exists()
        tmp.mkdir()
        group_rows = plan[off:off + batch]; t0 = time.monotonic(); es = []; obs = []; hist = [[] for _ in group_rows]
        noise = np.stack([np.random.default_rng(int(r['noise'])).random((CAP, 7)) for r in group_rows])
        assert 1 <= len(group_rows) <= batch
        try:
            for r in group_rows:
                assert sha(Path(r['bddl'])) == r['spec']
                e = OffScreenRenderEnv(bddl_file_name=r['bddl'], camera_names=['agentview'], camera_widths=256, camera_heights=256, hard_reset=True)
                es.append(e); obs.append(reset(e, int(r['seed'])))
                from binding_common import sig
                assert sig(e) == r['start'] and not goals(e).any()
            live = list(range(batch))
            for t in range(CAP):
                pics = [image(obs[i]) for i in live]
                act, ids, stats, old, h, z = pi.act(pics, noise[live, t], delta=delta[:len(live)])
                again = []
                for j, i in enumerate(live):
                    r = group_rows[i]; e = es[i]; pre = goals(e); s = e.get_sim_state().copy()
                    g = e.robots[0].gripper.current_action.copy()
                    obs[i], reward, _, _ = e.step(act[j].tolist()); post = goals(e); ok = int(e.check_success())
                    assert ok == int(reward > 0) == int(post.all())
                    hist[i].append((s, g, pre, post, digest(pics[j]), act[j].copy(), ids[j].copy(), stats[j].copy(),
                                    z[j].copy(), old[j].copy(), reward, h[j].copy(), pics[j].copy() if t % stride == 0 else None))
                    if not ok and t + 1 < CAP: again.append(i); continue
                    keys = 'states grip pre post imagesha actions ids stats logits old reward hidden rgb'.split()
                    data = {k: np.stack(v[::stride] if k == 'rgb' else v) for k, v in zip(keys, zip(*hist[i]))}
                    f = tmp / (r['seed'] + '_' + r['rep'] + '.npz')
                    rr = {k: v for k, v in r.items() if k != 'label'}
                    np.savez(f, **rr, **data, label=label, policy=policy, ok=ok, u=noise[i, :t + 1])
                    hist[i] = None
                live = again
                if t % 100 == 0: print('roll', tag, off, t, round(time.monotonic() - t0, 1), flush=True)
                if not live: break
            assert len(list(tmp.glob('*.npz'))) == batch
            fixed(tmp / 'timing.csv', [dict(tag=tag, off=off, policy=policy, seconds=time.monotonic() - t0)])
            tmp.rename(block)
            print('committed', tag, off + batch, flush=True)
        finally:
            for e in es: e.close()
    cpu([str(Path(__file__)), '--audit', tag])

def cpu(args):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='-1', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    subprocess.run([sys.executable, '-Bu'] + args, env=env, check=True)

def main():
    if sys.argv[1] == '--audit' or sys.argv[1] == '--blind':
        audit(sys.argv[2], sys.argv[1] == '--blind'); return
    assert sys.argv[1] == '--run'
    assert os.environ['CUDA_VISIBLE_DEVICES'] == UUID
    from online2_native import Logged
    pi = Logged()
    for tag in sys.argv[2:]:
        roll(pi, tag)

if __name__ == '__main__':
    main()
