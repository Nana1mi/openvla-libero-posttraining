"""Build the EMR2 dev panel plan from the existing locked evaluation layouts."""
import sys
from emr2_common import *

def main():
    prior = read('horizon/oneshot/plan.csv')
    base = [r for r in prior if r['stage'] == 'eval']
    assert len(base) == 24
    rows = []
    for k in (1, 2):
        for label in ('A', 'B'):
            tag = 'dev%d_%s' % (k, label)
            for r in sorted(base, key=lambda q: int(q['seed'])):
                rows.append(dict(tag=tag, stage='eval', seed=r['seed'], rep=str(k),
                                 noise=str(100 * int(r['seed']) + 91 + k),
                                 start=r['start'], bddl=r['bddl'], spec=r['spec'], label=label))
    ROOT.mkdir(parents=True, exist_ok=True)
    fixed(ROOT / 'plan.csv', rows)
    print('wrote dev plan', len(rows), sha(ROOT / 'plan.csv'))

if __name__ == '__main__':
    main()
