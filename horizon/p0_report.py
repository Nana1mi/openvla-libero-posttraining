"""Phase 0 reporting from episodes.csv (CPU only, standard library).

Usage: python -B horizon/p0_report.py [horizon/p0]
Prints greedy / sweep / groups summaries. No training, no policy code.
"""
import csv
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path


def read(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def greedy_table(rows):
    by = defaultdict(lambda: dict(n=0, ok=0, steps=0, ok_steps=0, fails=[]))
    for r in rows:
        d = by[int(r['task'])]
        d['n'] += 1
        d['ok'] += int(r['ok'])
        d['steps'] += int(r['n'])
        if int(r['ok']):
            d['ok_steps'] += int(r['n'])
        else:
            d['fails'].append(int(r['layout']))
    print('\n== greedy (official 50 init states per task) ==')
    print('task  ok/50  rate   mean_n  ok_n   failed_init')
    tot_ok = tot_n = 0
    for t in sorted(by):
        d = by[t]
        tot_ok += d['ok']; tot_n += d['n']
        print('%4d  %2d/%-2d %.3f %6.1f %6.1f  %s' % (
            t, d['ok'], d['n'], d['ok'] / d['n'], d['steps'] / d['n'],
            d['ok_steps'] / d['ok'] if d['ok'] else float('nan'), d['fails']))
    print('ALL   %d/%d %.3f' % (tot_ok, tot_n, tot_ok / max(1, tot_n)))


def paired(a, b):
    w = l = t = 0
    for x, y in zip(a, b):
        if x == 1 and y == 0: w += 1
        elif x == 0 and y == 1: l += 1
        else: t += 1
    return w, l, t


def sweep_table(rows):
    print('\n== sweep (12 fresh layouts per task; paired common random numbers) ==')
    by = defaultdict(dict)
    for r in rows:
        by[int(r['task'])][(str(r['layout']), str(r['temp']))] = int(r['ok'])
    temps = ['greedy', '0.5', '1.0', '1.6']
    print('task ' + ' '.join('%8s' % ('T=' + x) for x in temps) + '   T1.0 - greedy (w/l/t)   T1.6 - T1.0')
    for t in sorted(by):
        d = by[t]
        layouts = sorted({k[0] for k in d})
        res = {x: [d.get((lay, x), 0) for lay in layouts] for x in temps}
        line = '%4d ' % t + ' '.join('%5d/%-2d' % (sum(res[x]), len(res[x])) for x in temps)
        wlt = paired(res['1.0'], res['greedy'])
        wlt2 = paired(res['1.6'], res['1.0'])
        line += '   %2d/%2d/%2d   %2d/%2d/%2d' % (*wlt, *wlt2)
        print(line)


def groups_table(rows):
    print('\n== groups (12 layouts x G=8, T=1.0) ==')
    by = defaultdict(lambda: defaultdict(int))
    for r in rows:
        by[int(r['task'])][str(r['layout'])] += int(r['ok'])
    print('task  groups  all-fail(0)  mixed(1-7)  all-success(8)  mean_p  binom_E[allfail]')
    for t in sorted(by):
        counts = sorted(by[t].values(), reverse=True)
        g = defaultdict(int)
        for c in counts: g[c] += 1
        n = len(counts)
        p = sum(counts) / (8 * n)
        print('%4d  %6d  %5d (%.2f)  %4d (%.2f)  %5d (%.2f)   %.3f   %.3f' % (
            t, n, g[0], g[0] / n, sum(g[k] for k in range(1, 8)), sum(g[k] for k in range(1, 8)) / n,
            g[8], g[8] / n, p, (1 - p) ** 8))
        print('       per-layout successes: %s' % counts)


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('horizon/p0')
    for stage, fn in (('greedy', greedy_table), ('sweep', sweep_table), ('groups', groups_table)):
        p = root / stage / 'episodes.csv'
        if p.exists():
            rows = read(p)
            print('\n###', stage, len(rows), 'episodes', p)
            fn(rows)
        else:
            print('\n###', stage, 'missing:', p)


if __name__ == '__main__':
    main()
