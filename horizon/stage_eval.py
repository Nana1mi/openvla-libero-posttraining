"""Paired, fresh-layout evaluation for task-level vs stage-level advantages."""
from pathlib import Path
import sys
import hashlib
import numpy as np
import torch
from verify import read, save, sha, compare
from expand import tasks, bddl, predicates, root as pool
from kitchen_events import events

root = Path('horizon/stage_eval')
stage = Path('horizon/stage_controls/32')
risk = Path('horizon/risk_train/kitchen')
names = ['base', 'sft', 'grpo', 'phase', 'placement_only_change', 'closure_only_change']
spec = [(k, list(range(104100+100*k, 104108+100*k))) for k in (0, 1)]
expected = {s:k for k, seeds in spec for s in seeds}


def training():
    path = Path('horizon/event_sampling/32/episodes.csv')
    assert sha(path) == '1a65e0e0ed3c6933ee9ebf43f7febd11a75972def018183d24cfe5401d83afa9'
    rows = read(path)
    assert rows == read(pool/'episodes.csv')[:32]
    assert len({r['initial'] for r in rows}) == 8 and len(expected) == 16
    assert not set(expected).intersection(int(r['seed']) for r in rows)
    return rows


def weights(partial=False):
    rows = training()
    assert sha(stage/'updates.csv') == '6f2ea993dea40510500f2d4c8c3166618daded5ff80914226f6b915002fddd72'
    table = {r['method']:r for r in read(stage/'updates.csv')}
    if not partial:
        assert read(risk/'inputs.csv')[0]['source'] == sha(pool/'episodes.csv')
        status, = read(risk/'status.csv')
        assert status['status'] == 'trained' and int(status['mixed']) == 7
        table.update({r['arm']:r for r in read(risk/'updates.csv') if r['arm'] in ('sft','grpo')})
    heads = [torch.zeros(256,4096)]
    meta = []
    for a in names[3 if partial else 1:]:
        r = table[a]
        is_baseline = a in ('sft', 'grpo')
        p = risk/'ck'/(a+'.pt') if is_baseline else stage/(a+'.pt')
        assert str(p) == r['path'] and sha(p) == r['sha256']
        checks = [v for v in read((risk if is_baseline else stage)/'verified.csv')
                  if v['arm' if is_baseline else 'method'] == a]
        assert [(v['seed'], v['rep'], v['frames']) for v in checks] == [(v['seed'], v['rep'], v['frames']) for v in rows]
        assert abs(np.mean([float(v['kl']) for v in checks])-float(r['kl'])) < 1e-6
        assert int(r['frames']) == 1651 and int(r['steps']) == 64 and 0 < float(r['kl']) <= .006001
        w = torch.load(p, map_location='cpu', weights_only=True)
        assert w.shape == (256,4096) and w.dtype == torch.float32 and torch.isfinite(w).all()
        heads.append(w)
        meta.append(dict(arm=a, path=str(p), sha256=r['sha256']))
    assert len({r['sha256'] for r in meta}) == len(meta)
    return torch.stack(heads), meta


def object_name(e, k):
    goals = e.env.parsed_problem['goal_state']
    assert tuple(g[0].lower() for g in goals) == tasks[k][2]
    obj = goals[tasks[k][-1]][1]
    assert obj == ('akita_black_bowl_1', 'white_yellow_mug_1')[k]
    return obj


def frame(e):
    d = e.env
    k = e._stage_task
    obj = object_name(e, k)
    data = d.sim.data
    # Layout features: position of the movable object and two task predicates.
    return np.r_[data.site_xpos[d.robots[0].eef_site_id], data.body_xpos[d.obj_body_id[obj]], predicates(e, k)]


def contact(e):
    d = e.env
    obj = object_name(e, e._stage_task)
    return np.array([int(d.check_contact(d.robots[0].gripper.contact_geoms, d.objects_dict[obj].contact_geoms))])


def run():
    from collect import OffScreenRenderEnv, file
    import evaluate as ev
    from rep import run_panel
    def env(k):
        e = OffScreenRenderEnv(bddl_file_name=str(bddl(file.parent,k)), camera_names=['agentview'],
                               camera_widths=256, camera_heights=256, hard_reset=True)
        e._stage_task = k
        try:
            object_name(e,k)
        except Exception:
            e.close()
            raise
        return e
    ev.env, ev.frame, ev.contact, ev.tasks = env, frame, contact, {k:tasks[k][1] for k in (0,1)}
    w, meta = weights()
    if (root/'weights.csv').exists():
        assert read(root/'weights.csv') == meta
    else:
        save(root/'weights.csv',meta)
    run_panel(root, names, w.cuda(), spec, 4)


def audit(partial=False):
    import decode_audit
    _, meta = weights()
    assert read(root/'weights.csv') == meta
    rows = read(root/'episodes.csv')
    seeds = sorted({int(r['seed']) for r in rows})
    assert seeds == list(expected)[:len(seeds)] and len(seeds) in (4,8,12,16)
    assert partial or len(seeds) == 16
    assert len(rows) == len(seeds)*6 and len({r['layout'] for r in rows}) == len(seeds)
    assert len({r['initial'] for r in rows}) == len(seeds)
    assert not {r['initial'] for r in rows}.intersection(r['initial'] for r in training())
    scores, detail = {}, []
    for s in seeds:
        k = expected[s]
        batch = [r for r in rows if int(r['seed']) == s]
        assert [r['arm'] for r in batch] == names and len({(r['initial'], r['layout']) for r in batch}) == 1
        u = np.random.default_rng(100*s).random((520,7))
        scores[s] = {}
        for r in batch:
            n, y, a = int(r['n']), int(r['ok']), r['arm']
            p = root/'test'/f'{s}_{a}.npz'
            assert int(r['task']) == k and sha(p) == r['sha256'] and 0 < n <= 520 and (y or n == 520)
            with np.load(p, allow_pickle=False) as x:
                assert str(x['initial']) == r['initial'] and x['pre'].shape == x['post'].shape == (n,8)
                assert hashlib.sha256(x['pre'][0,3:9].tobytes()).hexdigest() == r['layout']
                pre, post = x['pre'][:,-2:], x['post'][:,-2:]
                result = events(k, pre, post)
                assert result['ok'] == y == int(x['ok']) == int(x['reward'][-1]>0)
                assert not (x['reward'][:-1]>0).any() and int(post[-1].sum()) == int(r['goals'])
                assert x['contact'].shape == (n,1) and np.isin(x['contact'], [0,1]).all()
                assert x['logits'].shape == (n,7,256) and np.isfinite(x['logits']).all()
                assert x['ids'].shape == (n,7) and len(x['states']) == len(x['imagesha']) == n
                np.testing.assert_array_equal(x['u'],u[:n])
                initial = tuple(x[key][0] for key in ('states','imagesha','pre','contact'))
                if a == 'base':
                    ref = initial
                for v, w in zip(initial,ref):
                    np.testing.assert_array_equal(v,w)
                scores[s][a] = y
                detail.append(dict(seed=s, task=k, arm=a, **result))
    decode_audit.panels['stage_eval'] = (104100,names)
    decode_audit.main('stage_eval')
    save(root/f'events_{len(rows)}.csv',detail)
    if partial:
        return
    pairs, summary = [], []
    for label, groups in [('all', [0,1]), ('drawer', [0]), ('microwave', [1])]:
        for a in names:
            sub = [r for r in detail if r['task'] in groups and r['arm'] == a]
            summary.append(dict(group=label, arm=a, n=len(sub), ok=sum(r['ok'] for r in sub),
                                inserted=sum(r['insert_count']>0 for r in sub), empty=sum(r['empty_event'] for r in sub)))
            for b in names:
                if b != a:
                    groupscores = [[scores[s][a]-scores[s][b] for s in spec[k][1]] for k in groups]
                    pairs.append(dict(group=label, arm=a, reference=b, **compare(groupscores)))
    save(root/'summary.csv',summary)
    save(root/'pairs.csv',pairs)
    print('phase vs terminal', [r for r in pairs if r['arm']=='phase' and r['reference']=='grpo'])


if __name__ == '__main__':
    if '--stage-only' in sys.argv:
        print('partial preflight', weights(True)[0].shape)
    elif '--check' in sys.argv:
        print('complete preflight', weights()[0].shape)
    elif '--audit' in sys.argv:
        audit('--partial' in sys.argv)
    else:
        assert len(sys.argv) == 1
        run()
