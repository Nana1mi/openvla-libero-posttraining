"""Recompute paired EMR2 outcomes from published rows, without model inference."""
from collections import Counter, defaultdict
from pathlib import Path
import csv
import math
import sys

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'horizon' / 'emr2'
OFFSETS = {'dev0': 91, 'dev1': 92, 'dev2': 93, 'fresh1': 95, 'fresh2': 96}


def read(f):
    with f.open(encoding='utf8', newline='') as h:
        return list(csv.DictReader(h))


def cluster_interval(deltas, repeats):
    """Percentiles of the full empirical paired layout bootstrap, no RNG.

    Each draw samples one layout, keeping all noise replicates and both
    policies together. Convolving integer count differences once per draw
    gives the exact distribution over all n**n ordered resamples.
    """
    n = len(deltas)
    counts = Counter(deltas)
    mass = {0: 1}
    for _ in range(n):
        new = defaultdict(int)
        for k, m in mass.items():
            for delta, freq in counts.items():
                new[k + delta] += m * freq
        mass = new
    assert sum(mass.values()) == n**n

    def percentile(num):
        cumulative = 0
        for k in sorted(mass):
            cumulative += mass[k]
            if cumulative * 40 >= num * n**n:
                return k / (n * repeats)

    return percentile(1), percentile(39)


def compare(data, block, panels, arm, ref):
    wins = losses = left = right = 0
    changes = defaultdict(list)
    for panel in panels:
        x, y = data[panel, arm], data[panel, ref]
        assert len(x) == 24 and x.keys() == y.keys()
        for seed in sorted(x):
            delta = x[seed] - y[seed]
            changes[seed].append(delta)
            wins += delta == 1
            losses += delta == -1
            left += x[seed]
            right += y[seed]
    n = 24 * len(panels)
    discordant = wins + losses
    tail = sum(math.comb(discordant, j) for j in range(min(wins, losses) + 1))
    p = min(1.0, 2 * tail / 2**discordant)
    repeats, = {len(v) for v in changes.values()}
    lo, hi = ('', '') if block == 'all4' else cluster_interval(
        [sum(v) for v in changes.values()], repeats)
    return dict(block=block, arm=arm, ref=ref, layouts=len(changes), n=n,
                arm_success=left, ref_success=right, wins=wins, losses=losses,
                ties=n-discordant, net=left-right, delta=(left-right)/n,
                p=p, layout_low=lo, layout_high=hi)


def main(write=False):
    if not __debug__:
        raise SystemExit('Run without -O to enable the checks.')
    artifacts = {Path(r['path']).stem: r['sha256']
                 for r in read(ROOT / 'ARTIFACTS_20261217.csv')}
    assert len(artifacts) == 9
    old = ROOT / 'horizon' / 'oneshot'
    for label in 'AB':
        artifacts[label] = read(old / label / 'checkpoint.csv')[0]['sha256']
        pools = []
        for source in ('oneshot', 'duo'):
            folder = DATA.parent / source / ('p1' + label)
            pool = read(folder / 'episodes.csv')
            assert pool == read(folder / 'checked.csv')
            pools.extend(pool)
        assert len(pools) == len({(r['seed'],r['rep']) for r in pools}) == 64
        assert len({r['seed'] for r in pools}) == 20
        assert all(r['policy'] == artifacts[label] for r in pools)

    fresh = read(DATA / 'fresh_layouts.csv')
    assert [int(r['seed']) for r in fresh] == list(range(231000, 231032))
    assert len({r['start'] for r in fresh}) == 32
    starts = {int(r['seed']):r['start'] for r in fresh}
    for source in ('oneshot', 'duo'):
        for row in read(DATA.parent / source / 'plan.csv'):
            seed = int(row['seed'])
            assert seed not in range(231000,231032)
            assert starts.setdefault(seed, row['start']) == row['start']
    assert len(starts) == len(set(starts.values()))
    plan = read(DATA / 'plan.csv')
    index = {(r['tag'],r['seed']):r for r in plan}
    assert len(index) == len(plan) == 528
    data, images = {}, {}
    paths = {f.stem:f for f in (DATA/'episodes').glob('*.csv')}
    assert len(paths) == 22
    paths.update({'dev0_'+a:old / ('eval_'+a) / 'episodes.csv' for a in 'AB'})
    for tag, path in paths.items():
        panel, label = tag.split('_', 1)
        base = 231000 if panel.startswith('fresh') else 192100
        values = data[panel,label] = {}
        for row in read(path):
            seed = int(row['seed'])
            assert seed not in values and row['label'] == label
            assert row['policy'] == artifacts[label], tag
            assert int(row['noise']) == 100*seed + OFFSETS[panel]
            assert row['initial'] == row['start'] == starts[seed]
            assert images.setdefault(seed,row['image']) == row['image']
            assert row['ok'] in ('0','1') and int(row['tokens']) == 7*int(row['n'])
            if panel != 'dev0':
                item = index.pop((tag,row['seed']))
                assert all(row[k] == v for k,v in item.items())
            values[seed] = int(row['ok'])
        assert set(values) == set(range(base,base+24))
    assert not index

    blocks = {k:[k] for k in OFFSETS}
    blocks.update(dev_comb=['dev1','dev2'], fresh_comb=['fresh1','fresh2'],
                  all4=['dev1','dev2','fresh1','fresh2'], ab3=['dev0','dev1','dev2'])
    pairs = {}
    def add(b, arm, ref):
        key = b,arm,ref
        if key not in pairs:
            pairs[key] = compare(data,b,blocks[b],arm,ref)
        return pairs[key]

    # In the original export, sa means the reference count and sb the arm count.
    for row in read(DATA / 'summary.csv'):
        result = add(row['block'], row['arm'], row['ref'])
        for key in ['n','wins','losses','net','sa','sb']:
            assert int(row[key]) == result[{'sa':'ref_success','sb':'arm_success'}.get(key,key)], row
        assert abs(float(row['p']) - result['p']) < 1e-12
    for block in ('fresh1','fresh2','fresh_comb','dev1','dev2','dev_comb','all4'):
        for arm, ref in [('B','A'),('sft30','A'),('srpoB','A'),('srpoB','B'),('srpoB','sft30')]:
            add(block, arm, ref)
    add('ab3','B','A')
    add('dev1','srpoB','grpoB300')
    main_result = pairs['fresh_comb','srpoB','A']
    advance = (main_result['net'] > 0 and main_result['p'] <= .10 and
               all(pairs[b,'srpoB','A']['net']>0 for b in ['fresh1','fresh2']))
    assert not advance and (main_result['wins'],main_result['losses']) == (8,7)
    assert cluster_interval([2]*24,2) == (1.0,1.0)
    records = [pairs[k] for k in sorted(pairs)]
    target = DATA / 'paired.csv'
    if write:
        with target.open('w',encoding='utf8',newline='') as f:
            out = csv.DictWriter(f,fieldnames=list(records[0]),lineterminator='\n')
            out.writeheader()
            out.writerows(records)
    assert read(target) == [{k:str(v) for k,v in r.items()} for r in records]
    print('EMR2: 528 new episodes, 48 reused baseline episodes,',len(records),'contrasts.')
    print('Confirmation:',main_result,'advance:',advance)


if __name__ == '__main__':
    if sys.argv[1:] not in ([],['--write']):
        raise SystemExit('usage: python verify_emr2.py [--write]')
    main('--write' in sys.argv)
