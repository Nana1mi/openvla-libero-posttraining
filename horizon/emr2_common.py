"""Shared helpers for the EMR2 follow-up experiment."""
import csv, hashlib, json, os, sys
from pathlib import Path
import numpy as np

ROOT = Path('horizon/emr2')
TASK = 'put both the alphabet soup and the tomato sauce in the basket'
PARTS = ['put the alphabet soup in the basket', 'put the tomato sauce in the basket']
UUID = 'GPU-REPLACE-WITH-YOUR-UUID'
CAP = 520
LO, HI = 31744, 32000
DEMO = Path('demo0.npz')
DEMO_SHA = '3c0151c092012f5c835a3e0a03aa3f489eed96a49972d502e2508faf4fdefca7'

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def read(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))

def fixed(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        assert read(path) == [{k: str(v) for k, v in r.items()} for r in rows], path
        return
    save(path, rows)

def save(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with open(tmp, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in w.fieldnames})
    tmp.replace(path)

def quant(a):
    st = json.loads(Path('native/model/config.json').read_text())['norm_stats']['libero_10']['action']
    assert st['mask'] == [True] * 6 + [False]
    l, h = [np.array(st[k])[:6] for k in ['q01', 'q99']]
    v = np.zeros_like(a, dtype=float)
    v[:, :6] = np.clip(2 * (a[:, :6] - l) / (h - l) - 1, -1, 1)
    v[:, 6] = 1 - np.clip(a[:, 6], 0, 1)
    ids = 32000 - np.digitize(v, np.linspace(-1, 1, 256))
    return ids

def goals(e):
    from binding_common import state
    return state(e)[[0, 2]]

def weight_path(label):
    return ROOT / 'weights' / (label + '.pt')

def load_delta(label, device='cpu'):
    import torch
    p = weight_path(label)
    assert p.exists(), p
    st = torch.load(p, map_location='cpu', weights_only=True)
    assert st['delta'].shape == (256, 4096) and torch.isfinite(st['delta']).all()
    return st['delta'].to(device)

def write_weight(label, state):
    import torch
    p = weight_path(label)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix('.pt.tmp')
    torch.save(state, tmp)
    tmp.replace(p)
