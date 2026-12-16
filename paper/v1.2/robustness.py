"""Paired source-document bootstrap for the interior check."""
import csv
from pathlib import Path
import numpy as np
root = Path(__file__).resolve().parent
with (root/"regions.csv").open(encoding="utf8") as f:
    records=list(csv.DictReader(f))
total=0
for region in ("separator","chunk","window","interior"):
    parts=[x for x in records if x["selection"]=="strict" and x["region"]==region]
    def diff(p):
        y=[float(x["weighted_gain_mnat"]) for x in parts if x["type"]==p]
        return y[-1]-y[0]
    delta=diff("hier")
    print(region,parts[0]["targets"],diff("flat"),delta)
    total+=delta
    if region=="chunk":
        boundary=total
print("boundary share",boundary/total,"total",total)
count,flat,hier,current_flat,current_hier,early_gain,current_gain = np.load(root/"clusters.npy")
ix = np.random.default_rng(2026).integers(0,len(count),(4000,len(count)),dtype=np.int32)
tot = count[ix].sum(axis=1)
print(len(count),"source documents,",count.sum(),"targets")
for name,y in (("flat",flat),("hier",hier),("difference",hier-flat),
               ("early gain at 65536",early_gain),("current gain at 65536",current_gain),
               ("current difference",current_hier-current_flat),
               ("interaction", (hier-flat)-(current_hier-current_flat))):
    print(name,1000*y.sum()/count.sum(),np.quantile(1000*y[ix].sum(axis=1)/tot,[.025,.975]))
denom = current_gain[ix].sum(axis=1)
assert np.all(denom > 0)
print("interior retention (%)",100*early_gain.sum()/current_gain.sum(),
      np.quantile(100*early_gain[ix].sum(axis=1)/denom,[.025,.975]))
with (root/"interior.csv").open(encoding="utf8") as f:
    next(f)
    for row in csv.reader(f):
        name=row[0]
        n,a,b=map(float,row[1:])
        print(f"{name:20s} {n:7.0f} {a*1000/n:7.3f} {b*1000/n:7.3f} {(b-a)*1000/n:7.3f}")

