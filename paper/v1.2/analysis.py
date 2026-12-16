"""Reproduce contrasts in millinats per token with only NumPy."""
from pathlib import Path
import csv
import numpy as np
ROOT = Path(__file__).resolve().parent
W = dict(np.load(ROOT/"windows.npz", allow_pickle=False))
sides = [8,16,32,64,128,256]
steps = [6,24,95,381,1524,6096]
def key(t, p, n, s=381):
    return f"{t}-{p}{n}-s{s}"
def gain(t,p,n,s=381,tail=False):
    suffix = "_tail" if tail else ""
    return 1000*(W["frozen"+suffix]-W[key(t,p,n,s)+suffix])
def analyse():
    idx = np.random.default_rng(2026).integers(0,1955,(4000,1955),dtype=np.int32)
    rows=[]
    def contrast(name,z):
        lo,hi = np.quantile(z[idx].mean(axis=1),[.025,.975])
        rows.append([name,*[f"{x:.6f}" for x in (z.mean(),lo,hi)]])
    for tail in [False,True]:
        def g(n,t="strict",p="hier",s=381):
            return gain(t,p,n,s,tail)
        def add(label,z):
            contrast(label+(" tail" if tail else ""),z)
        for n,s in zip(sides,steps):
            add(f"exposure {n}",g(n,s=s))
            for t in ["strict","oracle"]:
                for p in ["flat","hier"]:
                    add(key(t,p,n),g(n,t,p))
                    if n>8:
                        add(f"adjacent {t} {p} {n}",g(n,t,p)-g(n//2,t,p))
                add(f"hier over flat {t} {n}",g(n,t)-g(n,t,"flat"))
            add(f"early hier over current flat {n}",g(n)-g(n,"oracle","flat"))
            add(f"current over early hier {n}",g(n,"oracle")-g(n))
            add(f"current over early flat {n}",g(n,"oracle","flat")-g(n,p="flat"))
            add(f"gap reduction {n}",g(n)-g(n,p="flat")-g(n,"oracle")+g(n,"oracle","flat"))
        for lo in (8,64):
            h=g(256)-g(lo)
            f=g(256,p="flat")-g(lo,p="flat")
            add(f"early hier from {lo}",h)
            add(f"early flat from {lo}",f)
            add(f"interaction from {lo}",h-f)
        add("joint scaling from 64",g(256,s=6096)-g(64))
        add("longer at 256",g(256,s=6096)-g(256))
        # Estimate expansion separately under each selection time.
        # Use the same bootstrap draws for every cell in the contrast.
        cf = g(256,"oracle","flat")-g(8,"oracle","flat")
        ch = g(256,"oracle")-g(8,"oracle")
        ef = g(256,p="flat")-g(8,p="flat")
        eh = g(256)-g(8)
        add("current flat from 8",cf)
        add("current hier from 8",ch)
        add("current interaction from 8",ch-cf)
        add("timing by parameterization by expansion",(eh-ef)-(ch-cf))
        add("increase in timing gap flat",cf-ef)
        add("increase in timing gap hier",ch-eh)
        # Restrict the comparison to sizes where a read covers less than 1%.
        for p in ("flat","hier"):
            early = g(256,p=p)-g(64,p=p)
            current = g(256,"oracle",p)-g(64,"oracle",p)
            add(f"current {p} from 64",current)
            add(f"increase in timing gap {p} from 64",current-early)
    for k in W:
        if k.startswith("abl-"):
            contrast(k,1000*(W[k]-W["abl-none"]))
        if k.startswith("local-strict") and not k.endswith("_tail"):
            contrast(k,1000*(W["local-strict-n64-s381"]-W[k]))
    with (ROOT/"retention.csv").open("w",newline="",encoding="utf8") as f:
        w=csv.writer(f)
        w.writerow(["values","side","percent","lower_95","upper_95"])
        for p in ("flat","hier"):
            for n in sides:
                early = gain("strict",p,n)
                current = gain("oracle",p,n)
                # Ratio of paired means, never the mean of per-window ratios.
                denominator = current[idx].mean(axis=1)
                assert current.mean() > 0 and np.all(denominator > 0)
                ratios = 100 * early[idx].mean(axis=1) / denominator
                lo,hi = np.quantile(ratios,[.025,.975])
                w.writerow([p,n,*[f"{x:.6f}" for x in (100*early.mean()/current.mean(),lo,hi)]])
    with (ROOT/"contrasts.csv").open("w",newline="",encoding="utf8") as f:
        w=csv.writer(f)
        w.writerow(["comparison","mnat","lower_95","upper_95"])
        w.writerows(rows)
if __name__=="__main__":
    analyse()

