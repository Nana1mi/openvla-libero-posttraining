"""Summarize Phase 1 arms (CPU only): rollout group structure per round, eval panels, GRPO traces.

Usage: python -B horizon/p1_report.py [horizon/p1]
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

ARMS = {
    'A': 'ev_55_base',
    'B': 'ev_55_t55_EM10',
    'C': 'ev_55_t55_SFT30',
    'D': 'ev_55_t55_SFT30_EM10',
}


def read(p):
    with open(p, newline='') as f:
        return list(csv.DictReader(f))


def group_counts(rows):
    g = defaultdict(list)
    for r in rows:
        g[r['seed']].append(int(r['ok']))
    complete = [outcomes for outcomes in g.values() if len(outcomes) == 8]
    af = sum(not any(outcomes) for outcomes in complete)
    asc = sum(all(outcomes) for outcomes in complete)
    return len(complete), af, len(complete) - af - asc, asc, sum(sum(v) for v in g.values()), len(rows)


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('horizon/p1')
    rolls = root / 'rolls'
    print('== init eval panels (24 rollouts) ==')
    for arm, tag in ARMS.items():
        p = rolls / tag / 'episodes.csv'
        if p.exists():
            r = read(p)
            print(arm, tag, '%d/%d' % (sum(int(x['ok']) for x in r), len(r)))
        else:
            print(arm, tag, 'MISSING')
    print('\n== rounds: pool rollouts (9 layouts x 8) and eval ==')
    for arm in ARMS:
        for rnd in range(1, 7):
            p = rolls / ('%s_r%d_pool' % (arm, rnd)) / 'episodes.csv'
            if not p.exists():
                continue
            rows = read(p)
            ng, af, mix, asc, ok, n = group_counts(rows)
            line = '%s r%d: roll ok=%d/%d groups=%d all_fail=%d mixed=%d all_succ=%d' % (
                arm, rnd, ok, n, ng, af, mix, asc)
            if n < 72:
                line += ' | partial rollout, group statistics use complete G=8 groups'
            ep = rolls / ('ev_55_%s_r%d' % (arm, rnd)) / 'episodes.csv'
            if ep.exists():
                e = read(ep)
                line += ' | eval %d/%d' % (sum(int(x['ok']) for x in e), len(e))
            tr = root / 'fit' / ('%s_r%d' % (arm, rnd)) / 'trace.csv'
            if tr.exists():
                t = read(tr)
                last = t[-1]
                line += ' | kl=%s H=%s norm=%s' % (last['kl'], last['H'], last['total_norm'])
            print(line)


if __name__ == '__main__':
    main()
