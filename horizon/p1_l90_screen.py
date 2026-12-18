"""Route B coarse screening: greedy rollouts on LIBERO-90 official init states 0..3.

Each worker owns a task subset and writes horizon/p1/l90/<out>/episodes.csv.
No training. Uses p0_lib.run_batch (greedy branch).
"""
import argparse
import time
from pathlib import Path

import p0_lib as L

ROOT = Path('horizon/p1/l90')
INITS = [0, 1, 2, 3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tasks', required=True)
    ap.add_argument('--out', default='a')
    ap.add_argument('--inits', default='0,1,2,3')
    args = ap.parse_args()
    tasks = [int(x) for x in args.tasks.split(',')]
    inits = [int(x) for x in args.inits.split(',')]
    import torch
    from libero.libero import benchmark, get_libero_path
    from policy import Native
    assert torch.cuda.device_count() == 1
    suite = benchmark.get_benchmark_dict()['libero_90']()
    outdir = ROOT / args.out
    rawdir = outdir / 'raw'
    rawdir.mkdir(parents=True, exist_ok=True)
    ep_path = outdir / 'episodes.csv'
    done = L.read_csv(ep_path) if ep_path.exists() else []
    for r in done:
        assert L.sha(r['file']) == r['sha256'], r['file']
    donek = {(r['task'], r['layout']) for r in done}
    plan = [(t, i) for t in tasks for i in inits]
    todo = [(t, i) for t, i in plan if (str(t), str(i)) not in donek]
    print('plan', len(plan), 'done', len(done), 'todo', len(todo), flush=True)
    if not todo:
        return
    pi = Native()
    for t in tasks:
        rows = [i for (tt, i) in todo if tt == t]
        if not rows:
            continue
        tm = suite.get_task(t)
        bddl = (Path(get_libero_path('bddl_files')) / tm.problem_folder / tm.bddl_file)
        assert bddl.exists(), bddl
        meta = {t: dict(task=str(t), name=tm.name, language=tm.language, bddl=str(bddl))}
        jobs = [dict(stage='l90', task=str(t), layout=str(i), rep='', temp='greedy', noise='') for i in rows]
        t0 = time.monotonic()
        out = L.run_batch(pi, meta, jobs, suite, rawdir)
        done.extend(out)
        L.write_csv(ep_path, done, L.EP_FIELDS)
        print('committed', t, len(done), 'ok', sum(int(r['ok']) for r in out),
              'sec', round(time.monotonic() - t0, 1), flush=True)
    print('screen done', args.out, len(done), flush=True)


if __name__ == '__main__':
    main()
