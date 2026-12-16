"""Build aggregate endpoint checks without saving any tokens or document identifiers."""
import csv, json, hashlib
from pathlib import Path
import numpy as np
root = Path(__file__).resolve().parent
base = root.parents[1]
p = base/"data/prepared-pile"
runs = base/"runs/hier-scale"
raw = (p/"eval.bin").read_bytes()
assert hashlib.sha256(raw).hexdigest()=="228bfaebebb58794971490b647d9ac07f5a55bc5d526717070d6a09062563821"
a = np.frombuffer(raw,dtype="<u4")
offset = np.load(p/"eval.offsets.npy")
assert np.all(a[offset[1:]-1]==151643)
meta = [json.loads(x) for x in (p/"eval.jsonl").read_text(encoding="utf8").splitlines()]
assert len(meta)==len(offset)-1
pos=np.arange(1955*1024).reshape(1955,1024)[:,1:].flatten()
chunk=np.searchsorted(offset,pos,side="right")-1
eos=a[pos]==151643
start=(pos-offset[chunk]<32)&~eos
edge=(pos%1024<=32)&~(eos|start)
mask=~(eos|start|edge)
groups={"separator":eos,"chunk":start,"window":edge,"interior":mask}
def loss(mode,side,timing="strict"):
    return np.load(runs/f"{timing}-{mode}{side}-s381"/"eval_token_nll.npy").flatten().astype("f8")
flat=loss("flat",8)-loss("flat",256)
hier=loss("hier",8)-loss("hier",256)
base_loss=np.load(runs/"frozen"/"eval_token_nll.npy").flatten().astype("f8")
with (root/"regions.csv").open("w",newline="",encoding="utf8") as f:
    out=csv.writer(f)
    out.writerow(["selection","type","side","region","targets","gain_mnat","weighted_gain_mnat"])
    for t in ("strict","oracle"):
        for ptype in ("flat","hier"):
            for side in (8,16,32,64,128,256):
                z=1000*(base_loss-np.load(runs/f"{t}-{ptype}{side}-s381"/"eval_token_nll.npy").flatten().astype("f8"))
                for label,group in groups.items():
                    out.writerow([t,ptype,side,label,group.sum(),z[group].mean(),z[group].sum()/len(z)])
dom=np.array([m["domain"] for m in meta])
doc=np.array([m["doc"] for m in meta])
with (root/"interior.csv").open("w",newline="",encoding="utf8") as f:
    out=csv.writer(f)
    out.writerow(["domain","targets","flat_sum_nat","hier_sum_nat"])
    counts=np.bincount(chunk[mask],minlength=len(meta))
    ff=np.bincount(chunk[mask],weights=flat[mask],minlength=len(meta))
    hh=np.bincount(chunk[mask],weights=hier[mask],minlength=len(meta))
    for domain in sorted(set(dom),key=lambda d:-sum(counts[dom==d])):
        select=dom==domain
        out.writerow([domain,counts[select].sum(),ff[select].sum(),hh[select].sum()])
_,ids = np.unique(doc,return_inverse=True)
def current_sums(mode):
    delta=loss(mode,8,"oracle")-loss(mode,256,"oracle")
    return np.bincount(chunk[mask],weights=delta[mask],minlength=len(meta))
def large_gain(timing):
    delta=base_loss-loss("hier",256,timing)
    return np.bincount(chunk[mask],weights=delta[mask],minlength=len(meta))
values=np.array([np.bincount(ids,weights=t) for t in
                 (counts,ff,hh,current_sums("flat"),current_sums("hier"),
                  large_gain("strict"),large_gain("oracle"))])
np.save(root/"clusters.npy",values[:,values[0]>0],allow_pickle=False)

