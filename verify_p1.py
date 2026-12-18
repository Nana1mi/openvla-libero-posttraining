"""Verify the LIBERO-10/90 cold-start snapshot from public CSVs (CPU only)."""
import csv
import math
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent / 'horizon'
ARMS = {'A': 'base', 'B': 't55_EM10', 'C': 't55_SFT30', 'D': 't55_SFT30_EM10'}


def read(path):
    with (ROOT / path).open(encoding='utf8', newline='') as f:
        return list(csv.DictReader(f))


def successes(rows):
    return sum(int(r['ok']) for r in rows)


def pairs(arm, reference, keys):
    before = {tuple(r[k] for k in keys): r for r in reference}
    after = {tuple(r[k] for k in keys): r for r in arm}
    assert len(before) == len(reference) == len(after) == len(arm)
    assert before.keys() == after.keys()
    differences = Counter()
    for key, row in after.items():
        assert row['initial'] == before[key]['initial'], key
        differences[int(row['ok']) - int(before[key]['ok'])] += 1
    w, l, t = differences[1], differences[-1], differences[0]
    n = w + l
    p = min(1, 2 * sum(math.comb(n, i) for i in range(min(w, l) + 1)) / 2**n)
    return w, l, t, p


def rollout(tag, checkpoints, expected_n=None):
    folder = f'p1/rolls/{tag}'
    plan = read(f'{folder}/plan.csv')
    episodes = read(f'{folder}/episodes.csv')
    keys = ('tag', 'seed', 'rep', 'noise')
    planned = {tuple(r[k] for k in keys) for r in plan}
    observed = {tuple(r[k] for k in keys) for r in episodes}
    assert len(planned) == len(plan) and len(observed) == len(episodes)
    assert observed <= planned and set(r['tag'] for r in plan) == {tag}
    if expected_n is not None:
        assert len(episodes) == len(plan) == expected_n, tag
    for row in episodes:
        label = row['label']
        assert row['ok'] in {'0', '1'}
        assert row['policy'] == (label if label == 'base' else checkpoints[label]), tag
    return episodes


def verify_screening(checkpoints):
    greedy = read('p0/greedy/episodes.csv')
    assert sorted(Counter(r['task'] for r in greedy).values()) == [50] * 10
    assert successes(greedy) == 245
    sweep = read('p0/sweep/episodes.csv')
    by_temp = {temp: [r for r in sweep if r['temp'] == temp]
               for temp in ('greedy', '0.5', '1.0', '1.6')}
    assert all(len(r) == 120 for r in by_temp.values())
    assert [successes(r) for r in by_temp.values()] == [72, 66, 71, 85]
    hot = pairs(by_temp['1.6'], by_temp['1.0'], ('task', 'layout', 'noise'))
    assert hot[:3] == (32, 18, 70)
    assert pairs(by_temp['1.0'], by_temp['greedy'], ('task', 'layout', 'noise'))[:3] == (24, 25, 71)
    groups = defaultdict(list)
    for r in read('p0/groups/episodes.csv'):
        groups[r['task'], r['layout']].append(int(r['ok']))
    assert all(len(g) == 8 for g in groups.values())
    for task, expected in [('4', (60, 0)), ('8', (25, 1)), ('9', (53, 0))]:
        hits = [sum(g) for (t, _), g in groups.items() if t == task]
        assert len(hits) == 12 and (sum(hits), hits.count(0)) == expected
    totals = {str(t): 0 for t in range(90)}
    screen = read('p1/l90/episodes.csv')
    assert len({(r['task'], r['layout']) for r in screen}) == len(screen) == 360
    for row in screen:
        assert int(row['layout']) in range(4)
        totals[row['task']] += int(row['ok'])
    assert Counter(totals.values()) == {0: 73, 1: 9, 2: 1, 3: 4, 4: 3}
    confirm = {38: 8, 51: 13, 55: 2, 56: 6, 57: 8, 61: 6, 67: 15, 70: 0, 77: 0, 78: 1}
    assert set(confirm) == {int(t) for t, n in totals.items() if n in (1, 2)}
    for task, n in confirm.items():
        assert successes(rollout(f'l90c_t{task}', checkpoints, 24)) == n
    print('Screening verified. T=1.6 vs T=1.0:', hot)


def verify_training(checkpoints):
    pkeys = ('seed', 'noise')
    full_rounds = {'A': [12, 12, 15, 6, 7, 9], 'B': [6, 11],
                   'C': [8, 12, 6, 3, 8, 5], 'D': [5, 10]}
    evals = {}
    for task, totals in [(55, [2, 4, 1, 4, 3]), (70, [2, 1, 1, 2, 0])]:
        for suffix, ok in zip(('base', 'EM10', 'SFT10', 'SFT30', 'SFT30_EM10'), totals):
            label = suffix if suffix == 'base' else f't{task}_{suffix}'
            episodes = rollout(f'ev_{task}_{label}', checkpoints, 24)
            assert successes(episodes) == ok
            evals[task, label] = episodes
            if suffix != 'base':
                print(task, suffix, 'vs frozen:', pairs(episodes, evals[task, 'base'], pkeys))
    for arm, counts in full_rounds.items():
        for r, ok in enumerate(counts, 1):
            tag = f'{arm}_r{r}'
            episodes = rollout(f'{tag}_pool', checkpoints, 72)
            parent = ARMS[arm] if r == 1 else f'{arm}_r{r-1}'
            assert {x['label'] for x in episodes} == {parent}
            assert successes(episodes) == ok
            layouts = defaultdict(list)
            for row in episodes:
                layouts[row['seed']].append(int(row['ok']))
            assert len(layouts) == 9 and all(len(g) == 8 for g in layouts.values())
            failed = sum(not any(g) for g in layouts.values())
            complete = sum(all(g) for g in layouts.values())
            trace = read(f'p1/fit/{tag}/trace.csv')
            assert len(trace) == int(trace[-1]['step']) == 300, tag
            assert tuple(int(trace[-1][k]) for k in ('all_fail', 'mixed', 'all_success')) == (
                failed, 9 - failed - complete, complete)
    for arm, counts in {'A': [1, 4], 'C': [4, 1]}.items():
        panels = [rollout(f'ev_55_{arm}_r{r}', checkpoints, 24) for r in (3, 6)]
        assert [successes(p) for p in panels] == counts
        print(arm, 'r6 vs init:', pairs(panels[1], evals[55, ARMS[arm]], pkeys))
        print(arm, 'r6 vs r3:', pairs(panels[1], panels[0], pkeys))
    for arm, expected in [('B', (4, 36)), ('D', (3, 24))]:
        partial = rollout(f'{arm}_r3_pool', checkpoints)
        assert (successes(partial), len(partial)) == expected
        assert not (ROOT / f'p1/rolls/ev_55_{arm}_r3/episodes.csv').exists()
        print(arm, 'r3 partial rollout:', expected)


def main():
    if not __debug__:
        raise SystemExit('Run Python without -O to enable all checks.')
    fingerprints = {Path(r['file']).stem: r['sha256'] for r in read('p1/checkpoints.csv')}
    verify_screening(fingerprints)
    verify_training(fingerprints)



if __name__ == '__main__':
    main()
