"""Append confirmatory fresh-panel tags to plan.csv. CPU only, no model."""
import argparse
from emr2_common import *

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--labels', nargs='+', required=True)
    ap.add_argument('--draws', nargs='+', type=int, default=[1, 2])
    ap.add_argument('--limit', type=int, default=32)
    args = ap.parse_args()
    layouts = read(ROOT / 'fresh_layouts.csv')
    assert len(layouts) == 32
    layouts = sorted(layouts, key=lambda r: int(r['seed']))[:args.limit]
    plan = read(ROOT / 'plan.csv')
    have = {r['tag'] for r in plan}
    added = 0
    for label in args.labels:
        assert weight_path(label).exists(), label
        for k in args.draws:
            tag = 'fresh%d_%s' % (k, label)
            if tag in have: continue
            for r in layouts:
                plan.append(dict(tag=tag, stage='eval', seed=r['seed'], rep=str(k),
                                 noise=str(100 * int(r['seed']) + 94 + k),
                                 start=r['start'], bddl=r['bddl'], spec=r['spec'], label=label))
                added += 1
    if added:
        save(ROOT / 'plan.csv', plan)
        print('fresh appends', added, 'rows; plan', sha(ROOT / 'plan.csv'))
    else:
        print('no new fresh tags')

if __name__ == '__main__':
    main()
