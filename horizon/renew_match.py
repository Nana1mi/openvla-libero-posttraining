"""Prepare a conditional matched 2x2 TRAINING manifest. Does not access evaluation."""
from pathlib import Path
import csv, hashlib
root = Path(__file__).resolve().parent

def read(f):
    with f.open(newline="",encoding="utf8") as h:
        return list(csv.DictReader(h))

def rank(r):
    return hashlib.sha256(("match-20261215/"+r["seed"]).encode()).hexdigest()

def main():
    pools = {}
    for name, arm in [("old","retry"),("new","renew")]:
        rows = [r for r in read(root/arm/"selection.csv") if r["side"]=="fresh"]
        assert all(r["ok"]=="1" and r["rep"]=="0" for r in rows)
        for k in range(4):
            pools[name,k] = sorted((r for r in rows if int(r["task"])==k),key=rank)
    counts = [min(len(pools[p,k]) for p in ("old","new")) for k in range(4)]
    assert counts == [5,6,9,10]
    assert len(set(r["initial"] for g in pools.values() for r in g)) == 71
    data = []
    for target in ["old","new"]:
        for other in ["old","new"]:
            for k,m in enumerate(counts):
                side = target if k==3 else other
                for i,r in enumerate(pools[side,k][:m]):
                    n = 48//m + int(i<48%m)
                    times = [8*int((j+.5)*int(r["frames"])/n) for j in range(n)]
                    assert len(set(times)) == n and max(times) < int(r["n"])
                    data.append(dict(target=target,other=other,task=k,pool=side,seed=r["seed"],
                                     file=r["file"],sha256=r["sha256"],frames_used=n,
                                     times=" ".join(map(str,times))))
    for k in range(4):
        for arm in ("old","new"):
            groups = [[(r["seed"],r["times"]) for r in data if r["task"]==k and
                       r["pool"]==arm and r["other" if k==3 else "target"]==other]
                      for other in ("old","new")]
            assert groups[0]==groups[1] and len(groups[0])==counts[k]
            assert sum(len(t.split()) for _,t in groups[0])==48
    f = root/"renew"/"matched_plan.csv"
    if not f.exists():
        with f.open("x",newline="",encoding="utf8") as h:
            w=csv.DictWriter(h,fieldnames=list(data[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(data)
    assert read(f)==[{k:str(v) for k,v in r.items()} for r in data]
    print("conditional only",counts,len(data),hashlib.sha256(f.read_bytes()).hexdigest())

if __name__ == "__main__":
    main()
