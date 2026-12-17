"""Summarize new dev1 arm outcomes against A and B on the same layouts/noise."""
import csv, math, sys
from pathlib import Path
root = Path(__file__).resolve().parents[1]

def rd(p):
    with open(p) as f: return list(csv.DictReader(f))

def succ(name):
    rows = rd(root / 'episodes' / (name + '.csv'))
    return {r['seed']: (int(r['ok']), int(r['n'])) for r in rows}

def paired(a, b):
    keys = sorted(set(a) & set(b))
    wins = sum(1 for k in keys if b[k][0] == 1 and a[k][0] == 0)
    losses = sum(1 for k in keys if b[k][0] == 0 and a[k][0] == 1)
    n = wins + losses
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, j) for j in range(min(wins, losses) + 1)) / 2 ** n)
    return len(keys), sum(a[k][0] for k in keys), sum(b[k][0] for k in keys), wins, losses, p

A = succ('dev1_A'); B = succ('dev1_B')
if __name__ == '__main__':
    for name in sys.argv[1:]:
        S = succ(name)
        print('==', name, 'succ', sum(v[0] for v in S.values()), '/', len(S),
              ' vs A (n,A,this,w,l,p)=', paired(A, S), ' vs B=', paired(B, S))
        if len(S) != 24 or sum(v[0] for v in S.values()) != len(S):
            pass
    # detailed per-arm if asked with --detail
    if '--detail' in sys.argv:
        pass
