"""CPU only. Independent audit of two TRAINING pools. No evaluation inputs."""
import os, hashlib, csv
from pathlib import Path
import numpy as np

root = Path("horizon")
def read(f):
    with (root / f).open(newline="") as h:
        return list(csv.DictReader(h))

def fixed(name, rows):
    f = root / "renew" / (name + ".csv")
    if not f.exists():
        with f.open("x", newline="") as h:
            w = csv.DictWriter(h, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    assert read(f.relative_to(root)) == [{k:str(v) for k,v in r.items()} for r in rows]

def run():
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "-1"
    table, agg, starts = [], [], set()
    for label, source in [("old","retry"),("new","renew")]:
        rows = ([r for r in read("retry/allocation.csv") if r["arm"] == "fresh"]
                if source == "retry" else read("renew/episodes.csv"))
        selection = {r["seed"]:r for r in read(source+"/selection.csv") if r["side"] == "fresh"}
        assert len(rows) == 64 and set(selection) == {r["seed"] for r in rows if r["ok"]=="1"}
        for r in rows:
            k, n, ok = map(int, (r["task"],r["n"],r["ok"]))
            assert r["initial"] not in starts
            starts.add(r["initial"])
            f = Path(r["file"])
            assert "eval" not in f.parts and hashlib.sha256(f.read_bytes()).hexdigest() == r["sha256"]
            with np.load(f,allow_pickle=False) as z:
                assert int(z["seed"]) == int(r["seed"]) and str(z["initial"]) == r["initial"]
                pre, post, idx = z["pre"], z["post"], z["idx"]
                assert pre.shape == post.shape == (n,2) and np.array_equal(pre[1:],post[:-1])
                assert np.array_equal(idx,np.arange(0,n,8))
                assert int(post[-1].all()) == ok and not post[:-1].all(1).any()
                j = 1 if k == 0 else 0
                # A = object in container (tasks 0,1) or first placement (2,3).
                a, b = post[:,j].astype(bool), post[:,1-j].astype(bool)
                a0, b0 = pre[:,j].astype(bool), pre[:,1-j].astype(bool)
                # Separate already-true predicates from observed 0 -> 1 transitions.
                rise_a, rise_b = (~a0 & a), (~b0 & b)
                ever = int(a.any() and b.any())
                achieved = int(rise_a.any() and rise_b.any())
                ordered = int((np.maximum.accumulate(a) & rise_b).any())
                amount = int(selection[r["seed"]]["frames_used"]) if ok else 0
                ix = [idx[int((i+.5)*len(idx)/amount)] for i in range(amount)]
                if ok:
                    assert selection[r["seed"]]["sha256"] == r["sha256"]
                    assert len(set(ix)) == amount
                table.append(dict(pool=label,task=k,seed=r["seed"],ok=ok,initial_A=int(a0[0]),
                    initial_B=int(b0[0]),ever_false=ever*(1-ok),both_rise_false=achieved*(1-ok),
                    a_then_b_false=ordered*(1-ok),lost_A=int((a0 & ~a).any()),frames=amount,
                    A_only=int((a0[ix] & ~b0[ix]).sum()),B_only=int((~a0[ix] & b0[ix]).sum()),
                    rise_frame=int((rise_a[ix] | rise_b[ix]).sum()),
                    remaining=int(not ok and (a[-1] or b[-1])),sha256=r["sha256"]))
        for k in range(4):
            subset = [r for r in table if r["pool"] == label and r["task"] == k]
            assert len(subset) == 16 and sum(r["frames"] for r in subset) == 48
            agg.append(dict(pool=label,task=k,**{a:sum(r[a] for r in subset)
                          for a in list(subset[0])[3:-1]}))
    fixed("train_predicates",table)
    fixed("train_predicates_summary",agg)
    print("verified train only",len(starts),sum(r["frames"] for r in table))

if __name__ == "__main__":
    run()
