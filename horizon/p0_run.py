"""Phase 0 CLI. Usage:
  python -B -u horizon/p0_run.py --stage probe
  python -B -u horizon/p0_run.py --stage greedy --tasks 0,1,2,3,4 --out a
  python -B -u horizon/p0_run.py --stage sweep  --tasks 0,1,2,3,4 --out a
  python -B -u horizon/p0_run.py --stage groups --tasks 3,9 [--out a]
"""
import argparse

import p0_lib


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['probe', 'greedy', 'sweep', 'groups'])
    ap.add_argument('--tasks', default=None)
    ap.add_argument('--out', default=None)
    ap.add_argument('--limit-batches', type=int, default=None)
    a = ap.parse_args()
    if a.stage == 'probe':
        p0_lib.probe()
        return
    if a.tasks is None:
        tasks = list(range(10))
    else:
        tasks = [int(x) for x in a.tasks.split(',')]
    p0_lib.run(a.stage, tasks, a.limit_batches, a.out)


if __name__ == '__main__':
    main()
