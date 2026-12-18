"""Merge shard episode CSVs (episodes_a.csv, episodes_b.csv, ...) into episodes.csv in plan order."""
import sys

import p0_lib


def merge(stage):
    outdir = p0_lib.ROOT / stage
    plan = p0_lib.read_csv(outdir / 'plan.csv')
    rows = []
    for p in sorted(outdir.glob('episodes_*.csv')):
        rows.extend(p0_lib.read_csv(p))
    byk = {p0_lib.key(r): r for r in rows}
    assert len(byk) == len(rows), 'duplicate episode keys'
    out = [byk[p0_lib.key(r)] for r in plan if p0_lib.key(r) in byk]
    assert len(out) == len(byk), (len(out), len(byk), len(plan))
    p0_lib.write_csv(outdir / 'episodes.csv', out, p0_lib.EP_FIELDS)
    missing = [r for r in plan if p0_lib.key(r) not in byk]
    print('merged', stage, len(out), 'of', len(plan), 'missing', len(missing), flush=True)


if __name__ == '__main__':
    for s in sys.argv[1:]:
        merge(s)
