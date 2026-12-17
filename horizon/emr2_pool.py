"""Create combined on-policy pools from existing verified one-shot/duo samples (CSV only)."""
import os, sys
from pathlib import Path
from emr2_common import *

def merge(name, sources):
    rows = []
    for src in sources:
        r = read(Path(src) / 'episodes.csv')
        assert r == read(Path(src) / 'checked.csv'), src
        rows += r
    assert len({(r['seed'], r['rep']) for r in rows}) == len(rows)
    dest = ROOT / 'pools' / name
    dest.mkdir(parents=True, exist_ok=True)
    fixed(dest / 'episodes.csv', rows)
    fixed(dest / 'checked.csv', rows)
    fixed(dest / 'source.csv', [dict(path=str(Path(src) / 'episodes.csv'), sha256=sha(Path(src) / 'episodes.csv')) for src in sources])
    for r in rows:
        assert sha(Path(r['file'])) == r['sha256'], r['file']
    print('merged', name, len(rows), 'rows from', [str(s) for s in sources], 'data', sha(dest / 'episodes.csv'))

if __name__ == '__main__':
    merge('p1A_all', ['horizon/oneshot/p1A', 'horizon/duo/p1A'])
    merge('p1B_all', ['horizon/oneshot/p1B', 'horizon/duo/p1B'])
