"""Summarize dev panel A/B rollouts from the published episode tables."""
import csv, math, random, sys
from pathlib import Path
from collections import defaultdict

root = Path(__file__).resolve().parents[1]

def rd(p):
    with open(p) as f: return list(csv.DictReader(f))

def load(label):
    rows = []
    # existing published eval (noise offset 91)
    pub = root.parent / 'oneshot' / ('eval_%s' % label)
    if pub.exists():
        rows += [dict(r, noise_table='91', label=label) for r in rd(pub / 'episodes.csv')]
    for k in (1, 2):
        p = root / 'episodes' / ('dev%d_%s.csv' % (k, label))
        if p.exists():
            rows += [dict(r, noise_table=str(91 + k), label=label) for r in rd(p)]
    return rows

def paired(A, B):
    a = {(r['seed'], r['noise']): int(r['ok']) for r in A}
    b = {(r['seed'], r['noise']): int(r['ok']) for r in B}
    keys = sorted(set(a) & set(b))
    wins = sum(1 for k in keys if b[k] == 1 and a[k] == 0)
    losses = sum(1 for k in keys if b[k] == 0 and a[k] == 1)
    n = wins + losses
    # two-sided exact binomial p (McNemar exact)
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, j) for j in range(0, min(wins, losses) + 1)) / 2 ** n)
    return len(keys), sum(a[k] for k in keys), sum(b[k] for k in keys), wins, losses, p

for label in ['A', 'B']:
    rows = load(label)
    if not rows: continue
    bytab = defaultdict(list)
    for r in rows: bytab[r['noise_table']].append(r)
    print('==', label, 'total', len(rows), {k: sum(int(x['ok']) for x in v) for k, v in sorted(bytab.items())})
    print('  per layout:')
    per = defaultdict(dict)
    for r in rows: per[r['seed']][r['noise_table']] = int(r['ok'])
    for s in sorted(per):
        print('   ', s, per[s])

A = load('A'); B = load('B')
if A and B:
    print('\npaired B-A (all available):')
    print(' n, A_succ, B_succ, wins(B=1,A=0), losses(B=0,A=1), p_exact =', paired(A, B))
    for tab in sorted({r['noise_table'] for r in A} & {r['noise_table'] for r in B}):
        print(' table', tab, paired([r for r in A if r['noise_table'] == tab], [r for r in B if r['noise_table'] == tab]))
    # per-layout averages over shared tables
    tabs = sorted({r['noise_table'] for r in A} & {r['noise_table'] for r in B})
    pa = {r['seed']: int(r['ok']) for r in A if r['noise_table'] == tabs[0]}
    diffs = []
    for s in sorted(pa):
        va = [int(r['ok']) for r in A if r['seed'] == s and r['noise_table'] in tabs]
        vb = [int(r['ok']) for r in B if r['seed'] == s and r['noise_table'] in tabs]
        diffs.append((sum(vb) - sum(va)) / len(va))
    print('layout-mean diff B-A', sum(diffs) / len(diffs), 'positive/negative/zero',
          sum(d > 0 for d in diffs), sum(d < 0 for d in diffs), sum(d == 0 for d in diffs))
