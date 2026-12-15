"""Independent, CPU-only template reconstruction from audited raw action prefixes."""
import numpy as np
import hashlib, math, csv, os
from pathlib import Path
assert os.environ["CUDA_VISIBLE_DEVICES"]=="-1"
r=Path("horizon/ready")
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
train=read(r/"sources.csv")
table=read(r/"templates.csv")
bykey={}
for x in train:
    k=(x["seed"],x["arm"])
    path=Path("horizon/option/raw")/("_".join(k)+".npz")
    assert k not in bykey and hashlib.sha256(path.read_bytes()).hexdigest()==x["sha256"]
    with np.load(path,allow_pickle=False) as z:
        bykey[k]=z["actions"][:40,:6].astype(float)
seeds={s for s,a in bykey}
assert len(seeds)==24 and len(bykey)==96
assert {s for s in seeds}.isdisjoint(row["seed"] for row in read(r/"plan.csv"))
assert len(table)==160
gap=0
for row in table:
    choices={"W":[],"G":["A0","A1"],"H":["B0","B1"],"M":["A0","B0"]}[row["mode"]]
    for j in range(6):
        y=math.fsum(float(bykey[s,a][int(row["t"]),j]) for s in seeds for a in choices)/48
        gap=max(gap,abs(y-float(row["u"+str(j)])))
assert gap<1e-12
print("verified all 960 template components, max error",gap)
