"""torch.compile + bf16 autocast: nearest-neighbour matching (argmax of a similarity, then gather) fails at run time.

    python run.py [N=196] [bf16=1] [backward=1] [D=64]

Eager mode with bf16 autocast and compiled fp32 both work. Compiled with bf16 autocast stops with
"NRT status 1006, one or more indirect memcopies and/or embedding updates are out of bound".
"""
import sys

import torch
import torch.nn.functional as F
import torch_neuronx  # noqa: F401

def versions():
    import importlib.metadata as md
    import platform

    found = []
    for n in ("torch", "torch-neuronx", "neuronx-cc"):
        try:
            found.append(f"{n} {md.version(n)}")
        except md.PackageNotFoundError:
            pass
    return ", ".join(found) + f", Python {platform.python_version()}"

a = [int(v) for v in sys.argv[1:]]
N, BF16, BACKWARD, D = (a + [196, 1, 1, 64][len(a):])[:4]
B = 4


def match(x1, x2):
    sim = F.normalize(x1, dim=-1) @ F.normalize(x2, dim=-1).transpose(1, 2)  # [B, N, N]
    idx = sim.argmax(dim=-1)  # nearest neighbour of every row of x1 in x2
    aligned = torch.gather(x2, dim=1, index=idx.unsqueeze(-1).expand(-1, -1, x2.shape[-1]))
    return F.mse_loss(x1, aligned), idx


def run(device, compiled):
    g = torch.Generator().manual_seed(0)
    x1, x2 = (torch.randn(B, N, D, generator=g).to(device).requires_grad_(bool(BACKWARD)) for _ in range(2))
    f = torch.compile(match, backend="neuron", dynamic=False) if compiled else match
    with torch.autocast(device, dtype=torch.bfloat16, enabled=bool(BF16)):
        loss, idx = f(x1, x2)
    if BACKWARD:
        loss.backward()
    return float(loss.detach().float().cpu()), idx.cpu()


print(versions())
print(f"B={B} N={N} D={D} bf16={BF16} backward={BACKWARD}")
ref_loss, ref_idx = run("cpu", False)
print(f"  cpu       loss {ref_loss:.5f}  max index {int(ref_idx.max())}")
bad = False
for tag, compiled in (("eager", False), ("compiled", True)):
    try:
        loss, idx = run("neuron", compiled)
        same = float((idx == ref_idx).float().mean())
        print(f"  {tag:9s} loss {loss:.5f}  max index {int(idx.max())}  indices equal to CPU: {same:.1%}")
    except Exception as e:  # noqa: BLE001
        bad = bad or compiled
        msg = " ".join(str(e).split())
        i = msg.find("NRT")
        print(f"  {tag:9s} {type(e).__name__}: {msg[max(i, 0):max(i, 0) + 230]}")
print("RESULT:", "BUG REPRODUCED (compiled run fails)" if bad else "runs")
