"""Check all rows against ProductKeyMemory.lookup_values on a saved pilot."""
import sys
from pathlib import Path
import torch
root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
from slm.memory import ProductKeyMemory

@torch.no_grad()
def run(arm):
    path = root / "runs/fixedE" / f"{arm}-hier64-hlr1-s381" / "trainable.pt"
    state = torch.load(path, map_location="cpu", weights_only=True)
    parents = [1, 8, 16, 32]
    m = ProductKeyMemory(1024, "shift_strict" if arm=="strict" else "oracle",
        n_sub=64, d_q=512, topk=32, readout="attn_sink",
        sparse_values=True, value_dtype=torch.bfloat16, hier_sides=parents)
    m.load_state_dict({k[7:]: v for k,v in state.items() if k.startswith("memory.")}, strict=False)
    for key in ["memory.values"]+[f"memory.values_hier.{i}" for i in range(4)]:
        assert torch.equal(state[key],m.state_dict()[key[7:]])
    full = m.lookup_values(torch.arange(4096)).view(64,64,1024)
    folded = state["memory.values"].float().view(64,64,1024)
    for i, s in enumerate(parents):
        p = state[f"memory.values_hier.{i}"].view(s,s,1024).float()
        folded += p.repeat_interleave(64//s,0).repeat_interleave(64//s,1)
    assert torch.equal(full,folded)
    err = folded.bfloat16().float() - full
    print(arm,"FP32 max error",float((full-folded).abs().max()),"BF16 relative L2",float(err.norm()/full.norm()))
if __name__ == "__main__":
    for arm in ("strict","oracle"):
        run(arm)

