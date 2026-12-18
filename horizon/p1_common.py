"""Phase 1 single-task helpers: LIBERO task meta, action quantization, weight store."""
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path('horizon/p1')
WEIGHTS = ROOT / 'weights'
ROLLS = ROOT / 'rolls'
CAP = 520
WAIT = 10
DUMMY = [0.0] * 6 + [-1.0]
LO, HI = 31744, 32000
BATCH = 12


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp%d' % os.getpid())
    with open(tmp, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, '') for k in fields})
    tmp.replace(path)


def quant(a):
    """Quantize raw 7-D LIBERO actions into OpenVLA action-token ids (libero_10 stats)."""
    st = json.loads(Path('native/model/config.json').read_text())['norm_stats']['libero_10']['action']
    assert st['mask'] == [True] * 6 + [False]
    l, h = [np.array(st[k])[:6] for k in ['q01', 'q99']]
    v = np.zeros_like(a, dtype=float)
    v[:, :6] = np.clip(2 * (a[:, :6] - l) / (h - l) - 1, -1, 1)
    v[:, 6] = 1 - np.clip(a[:, 6], 0, 1)
    return 32000 - np.digitize(v, np.linspace(-1, 1, 256))


def task_info(suite_name, task):
    from libero.libero import benchmark, get_libero_path
    suite = benchmark.get_benchmark_dict()[suite_name]()
    t = suite.get_task(task)
    bddl = Path(get_libero_path('bddl_files')) / t.problem_folder / t.bddl_file
    assert bddl.exists(), bddl
    return dict(suite=suite_name, task=int(task), name=t.name, language=t.language, bddl=str(bddl))


def weight_path(label):
    return WEIGHTS / (label + '.pt')


def load_state(label):
    import torch
    p = weight_path(label)
    assert p.exists(), p
    st = torch.load(p, map_location='cpu', weights_only=True)
    assert tuple(st['delta'].shape) == (256, 4096) and torch.isfinite(st['delta']).all()
    return st


def save_state(label, state):
    import torch
    p = weight_path(label)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + '.tmp')
    torch.save(state, tmp)
    tmp.replace(p)
    return sha(p)


def zero_state(label='A0'):
    import torch
    return dict(label=label, parent='base', delta=torch.zeros(256, 4096), ema=torch.zeros(256, 4096),
                optimizer=None, step=0)


def parse_seeds(s):
    out = []
    for part in s.split(','):
        part = part.strip()
        if '-' in part:
            a, b = part.split('-')
            out.extend(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    assert len(out) == len(set(out)), 'duplicate seeds'
    return out
