"""selective_scan_chunked vs mamba_ssm v1.2.0 selective_scan_ref: outputs, last state and gradients (CPU, float32 as in training)."""
import sys
from pathlib import Path

import torch

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here / "mamba_shim"))
sys.path.insert(0, str(here))
from mamba_ssm.ops.selective_scan_interface import selective_scan_ref  # noqa: E402
from scan_chunked import selective_scan_chunked  # noqa: E402

torch.manual_seed(0)
worst = 0.0
for (b, d, n, L, chunk, bdim) in [(2, 12, 16, 100, 16, 3), (2, 8, 16, 257, 32, 3), (1, 8, 4, 64, 16, 4)]:
    u = torch.randn(b, d, L, dtype=torch.float32, requires_grad=True)
    dt = torch.randn(b, d, L, dtype=torch.float32, requires_grad=True)
    A = -torch.rand(d, n, dtype=torch.float32).mul(16).add(0.5).requires_grad_()
    shp = (b, n, L) if bdim == 3 else (b, 2, n, L)
    Bv = torch.randn(*shp, dtype=torch.float32, requires_grad=True)
    Cv = torch.randn(*shp, dtype=torch.float32, requires_grad=True)
    D = torch.randn(d, dtype=torch.float32, requires_grad=True)
    z = torch.randn(b, d, L, dtype=torch.float32, requires_grad=True)
    db = torch.randn(d, dtype=torch.float32, requires_grad=True)
    args = (u, dt, A, Bv, Cv, D, z, db, True, True)
    res = []
    for f in (selective_scan_ref, lambda *a: selective_scan_chunked(*a, chunk=chunk)):
        # both cast to float32 internally, as in mamba_ssm
        y, last = f(*args)
        g = torch.autograd.grad((y.double() ** 2).sum() + last.double().sum(), [u, dt, A, Bv, Cv, D, z, db])
        res.append([y.detach(), last.detach()] + [x.detach() for x in g])
    for a, c in zip(*res):
        rel = ((a.double() - c.double()).abs().max() / a.double().abs().max().clamp_min(1e-12)).item()
        worst = max(worst, rel)
    print(f"b{b} d{d} n{n} L{L} chunk{chunk} B{bdim}D: max relative difference so far {worst:.2e}")
print("PASS" if worst < 1e-4 else "FAIL", worst)
