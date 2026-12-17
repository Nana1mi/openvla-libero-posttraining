"""Append eval tags for new labels using the locked dev layouts/noise tables. CPU only."""
import argparse
from emr2_common import *

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--labels', nargs='+', required=True)
    ap.add_argument('--k', nargs='+', type=int, default=[1, 2])
    args = ap.parse_args()
    plan = read(ROOT / 'plan.csv')
    have = {r['tag'] for r in plan}
    base_rows = {}
    for k in args.k:
        base = 'dev%d_A' % k
        rows = [r for r in plan if r['tag'] == base]
        assert len(rows) == 24, base
        base_rows[k] = rows
    added = 0
    for label in args.labels:
        assert weight_path(label).exists(), label
        for k in args.k:
            tag = 'dev%d_%s' % (k, label)
            if tag in have:
                continue
            for r in base_rows[k]:
                nr = dict(r); nr['tag'] = tag; nr['label'] = label
                plan.append(nr); added += 1
    if added:
        fixed(ROOT / 'plan_updated.csv', plan) if False else save(ROOT / 'plan.csv', plan)
        print('appended', added, 'rows; plan', sha(ROOT / 'plan.csv'))
    else:
        print('nothing to add')

if __name__ == '__main__':
    main()
