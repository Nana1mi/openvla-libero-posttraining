"""Recompute selected endpoints from the public tables. Standard library only."""
import csv
import hashlib
from collections import Counter
from pathlib import Path

root = Path(__file__).resolve().parent
if not __debug__:
    raise SystemExit("Run Python without -O to enable all checks.")

def read(path):
    with (root / "horizon" / path).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))

def paired(path, n, expected):
    rows = read(path + "/episodes.csv")
    seen, initial = set(), {}
    counts = {a: 0 for a in expected}
    for row in rows:
        a, s = row["arm"], row["seed"]
        assert (s, a) not in seen and row["ok"] in {"0", "1"}
        seen.add((s, a))
        state = (row["initial"], row.get("image"), row.get("noise"))
        assert initial.setdefault(s, state) == state
        counts[a] += int(row["ok"])
    assert len(initial) == n and len(seen) == n * len(counts)
    assert counts == expected, (path, counts)
    print(path, counts)
    return set(initial)

def folds(path, n, expected):
    rows = read(path + "/episodes.csv")
    hits, size = Counter(), Counter()
    assert len(set((r["seed"], r["arm"]) for r in rows)) == len(rows)
    for r in rows:
        a = r["arm"].split("_")[0]
        size[a] += 1
        hits[a] += int(r["ok"])
    assert all(m == (n if k == "base" else 2*n) for k, m in size.items())
    assert dict(hits) == expected, (path, hits)
    print(path, dict(hits))

def main():
    lines = (root / "SHA256SUMS").read_text(encoding="utf8").splitlines()
    for line in lines:
        sha, path = line.split("  ", 1)
        f = (root / path).resolve()
        assert f.is_relative_to(root) and hashlib.sha256(f.read_bytes()).hexdigest() == sha, path
    print("Verified files:", len(lines))
    one = paired("original_eval", 32, dict(base=21,sft=17,grpo=18,sdpo=20,route=18,srpo=23))
    two = paired("online2/eval", 32, dict(base=14,sft=15,grpo=17,sdpo=16,route=15,srpo=15))
    assert not one & two
    folds("isolate_eval", 32, dict(base=16,ds=40,teach=34,neg=29,route=31,other=32,d4=30))
    folds("clause_eval", 24, dict(base=8,ds=23,js=24,shift=21,d4=20,entropy=15))
    folds("retest_eval", 24, dict(base=7,ds=20,js=27,shift=21,d4=22,entropy=29))
    probe = read("probe2/episodes.csv")
    assert Counter(r["arm"] for r in probe) == dict(old=26,ema=26,new=26)
    assert Counter(r["arm"] for r in probe if r["ok"]=="1") == dict(ema=3,new=1)
    paired("delay/eval", 36, dict(base=17,early=16,late=15,random=16,both=19))
    paired("retry/eval", 48, dict(base=23,fresh=30,retry=21,shuffle=27,repeat=22))
    effects = read("credit/effects.csv")
    assert len(effects) == 80 and sum(r["pattern"][0]=="0" for r in effects) == 42
    assert not any(r["pattern"]=="0001" for r in effects)
    options = read("option/episodes.csv")
    assert len(options)==144 and options==read("option/checked.csv")
    y = {(r["seed"],r["arm"]):int(r["ok"]) for r in options}
    seeds = {s for s,a in y}
    assert len(y)==144 and len(seeds)==24
    d = lambda s,i:y[s,"A"+i]-y[s,"B"+i]
    u = sum(v for (s,a),v in y.items() if a[-1] in "01")/4
    swap = u + sum(d(s,"0")*d(s,"1") for s in seeds)/2
    same = u + sum(d(s,i)**2 for s in seeds for i in "01")/4
    assert (u,swap,same)==(18.25,19.75,23)
    assert sum(float(r["ridge"]) for r in read("option/decisions.csv"))==20
    train = read("renew/episodes.csv")
    assert len(train)==64 and sum(int(r["ok"]) for r in train)==40
    assert len(read("renew/updates.csv"))==48
    print("Verified paired outcomes, teacher probes, credit, options and the replication training pool.")

if __name__ == "__main__":
    main()
