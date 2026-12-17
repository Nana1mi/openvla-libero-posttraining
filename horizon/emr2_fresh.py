"""Prepare fresh locked layouts for confirmatory evaluation. CPU only, no rendering."""
import os, sys
from pathlib import Path
import csv
from emr2_common import *

N = 32
SEEDS = list(range(231000, 231000 + N))

def collect_used():
    seeds = set(); starts = set(); files = list(Path('horizon').rglob('plan.csv'))
    for f in files:
        with open(f, newline='') as fh:
            rd = csv.DictReader(fh)
            cols = rd.fieldnames or []
            for r in rd:
                if 'seed' in r and r['seed'].lstrip('-').isdigit(): seeds.add(int(r['seed']))
                if 'start' in r and r['start']: starts.add(r['start'])
    return seeds, starts, len(files)

def main():
    from reset_branch import reset, ControlEnv
    from libero.libero import get_libero_path
    import json
    task = 'put both the alphabet soup and the tomato sauce in the basket'
    p = Path(get_libero_path('bddl_files')) / 'libero_10' / ('LIVING_ROOM_SCENE2_' + task.replace(' ', '_') + '.bddl')
    assert '(:language ' + task + ')' in p.read_text()
    used, used_starts, nf = collect_used()
    assert not set(SEEDS) & used, sorted(set(SEEDS) & used)
    e = ControlEnv(bddl_file_name=str(p), has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False,
                   camera_names=['agentview'], camera_widths=256, camera_heights=256, hard_reset=True)
    rows = []; sigs = set()
    try:
        for s in SEEDS:
            reset(e, s)
            assert not goals(e).any()
            sg = __import__('binding_common').sig(e)
            assert sg not in sigs and sg not in used_starts, s
            sigs.add(sg)
            rows.append(dict(seed=str(s), start=sg, bddl=str(p), spec=sha(p)))
    finally:
        e.close()
    fixed(ROOT / 'fresh_layouts.csv', rows)
    print('prepared', len(rows), 'fresh layouts from', nf, 'plans; data', sha(ROOT / 'fresh_layouts.csv'))

if __name__ == '__main__':
    main()
