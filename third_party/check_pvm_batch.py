"""Batched PVM forward (ultralight.py) == the official four sequential Mamba calls (CPU, float32)."""
import sys
from pathlib import Path

import torch

here = Path(__file__).resolve().parent
sys.path[:0] = [str(here / "mamba_shim"), str(here)]
from ultralight import PVMLayer  # noqa: E402

torch.manual_seed(0)
layer = PVMLayer(24, 32).eval()
x = torch.randn(2, 24, 16, 16)
with torch.no_grad():
    new = layer(x)
    B, C = x.shape[:2]
    xf = layer.norm(x.reshape(B, C, -1).transpose(-1, -2))
    parts = [layer.mamba(p) + layer.skip_scale * p for p in torch.chunk(xf, 4, dim=2)]   # official: one call each
    old = layer.proj(layer.norm(torch.cat(parts, dim=2))).transpose(-1, -2).reshape(B, 32, 16, 16)
diff = (new - old).abs().max().item()
print("max abs difference", diff, "PASS" if diff < 1e-5 else "FAIL")
