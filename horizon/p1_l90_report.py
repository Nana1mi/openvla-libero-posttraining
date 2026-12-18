"""Summarize the LIBERO-90 coarse greedy screen (horizon/p1/l90/{a,b}/episodes.csv).

Usage: python -B horizon/p1_l90_report.py [horizon/p1/l90]
Writes merged episodes.csv in the root and prints per-task success counts.
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path


def read(p):
    with open(p, newline='') as f:
        return list(csv.DictReader(f))


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('horizon/p1/l90')
    rows, fields = [], None
    for sub in sorted(root.glob('*/episodes.csv')):
        r = read(sub)
        if r and fields is None:
            fields = list(r[0])
        rows.extend(r)
    if not rows:
        print('no episodes'); return
    tasks = defaultdict(lambda: [0, 0, 0])
    for r in rows:
        t = tasks[int(r['task'])]
        t[0] += int(r['ok']); t[1] += 1; t[2] += int(r['n'])
    merged = root / 'episodes.csv'
    tmp = merged.with_name(merged.name + '.tmp')
    with open(tmp, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for r in sorted(rows, key=lambda q: (int(q['task']), int(q['layout']))):
            w.writerow(r)
    tmp.replace(merged)
    print('rows', len(rows), 'tasks', len(tasks), 'merged', merged)
    hist = defaultdict(list)
    for t in sorted(tasks):
        ok, n, steps = tasks[t]
        hist[ok].append(t)
    for ok in sorted(hist):
        print('ok=%d/4 (n_tasks=%d): %s' % (ok, len(hist[ok]), hist[ok]))
    for t in sorted(tasks):
        ok, n, steps = tasks[t]
        if ok:
            print(t, ok, '/', n, 'mean_n', round(steps / n, 1))


if __name__ == '__main__':
    main()
