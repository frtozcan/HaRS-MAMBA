"""Build the pure-PyTorch stand-in for mamba_ssm and the patched UltraLight VM-UNet.

mamba_shim/mamba_ssm/
    modules/mamba_simple.py           verbatim copy of state-spaces/mamba v1.2.0 (Apache-2.0); without
                                      causal_conv1d it already takes its non-fused path (nn.Conv1d + selective_scan_fn)
    ops/selective_scan_interface.py   selective_scan_ref copied verbatim from v1.2.0; selective_scan_fn =
                                      scan_chunked.selective_scan_chunked (same arithmetic, see check_scan.py)
ultralight.py                         official UltraLight_VM_UNet.py (MIT) with two mechanical changes:
                                      trunc_normal_ from torch.nn.init instead of timm; logits instead of sigmoid.
"""
from pathlib import Path

here = Path(__file__).resolve().parent
pkg = here / "mamba_shim" / "mamba_ssm"
(pkg / "modules").mkdir(parents=True, exist_ok=True)
(pkg / "ops").mkdir(parents=True, exist_ok=True)
(pkg / "__init__.py").write_text("from mamba_ssm.modules.mamba_simple import Mamba  # noqa: F401\n", encoding="utf-8")
(pkg / "modules" / "__init__.py").write_text("", encoding="utf-8")
(pkg / "ops" / "__init__.py").write_text("", encoding="utf-8")
# The causal_conv1d / mamba_ssm wheels installed on this machine import but their CUDA DLLs do not load
# (built for an older torch).  Shadow causal_conv1d so mamba_simple takes its documented nn.Conv1d path.
cc = here / "mamba_shim" / "causal_conv1d"
cc.mkdir(parents=True, exist_ok=True)
(cc / "__init__.py").write_text('raise ImportError("causal_conv1d disabled: CUDA extension unavailable; '
                                'mamba_simple falls back to nn.Conv1d")\n', encoding="utf-8")
(pkg / "modules" / "mamba_simple.py").write_text(
    "# VERBATIM copy of state-spaces/mamba v1.2.0 mamba_ssm/modules/mamba_simple.py (Apache-2.0)\n"
    + (here / "mamba_simple_v120.py").read_text(encoding="utf-8"), encoding="utf-8")

src = (here / "selective_scan_interface_v120.py").read_text(encoding="utf-8")
i, j = src.index("def selective_scan_ref"), src.index("\nclass MambaInnerFn")
shim = ('"""Stand-in for mamba_ssm.ops.selective_scan_interface (no CUDA extension).\n'
        'selective_scan_ref: verbatim from state-spaces/mamba v1.2.0 (Apache-2.0).\n'
        'selective_scan_fn: chunked pure-PyTorch evaluation of the same recurrence (third_party/scan_chunked.py)."""\n'
        "import sys\nfrom pathlib import Path\n\nimport torch\nimport torch.nn.functional as F\n"
        "from einops import rearrange, repeat\n\n"
        "sys.path.insert(0, str(Path(__file__).resolve().parents[3]))\n"
        "from scan_chunked import selective_scan_chunked as selective_scan_fn  # noqa: E402,F401\n\n"
        "mamba_inner_fn = None\n\n\n" + src[i:j])
(pkg / "ops" / "selective_scan_interface.py").write_text(shim, encoding="utf-8")

ul = (here / "ultralight_official.py").read_text(encoding="utf-8")
for a, b in [("from timm.models.layers import trunc_normal_", "from torch.nn.init import trunc_normal_"),
             ("        return torch.sigmoid(out0)", "        return out0"),
             # the four channel groups go through the SAME Mamba module one after another; run them as one batch
             # (sequences in a batch are independent in Mamba, so the result is identical, only fewer kernel calls)
             ("        x_mamba1 = self.mamba(x1) + self.skip_scale * x1\n"
              "        x_mamba2 = self.mamba(x2) + self.skip_scale * x2\n"
              "        x_mamba3 = self.mamba(x3) + self.skip_scale * x3\n"
              "        x_mamba4 = self.mamba(x4) + self.skip_scale * x4\n",
              "        _m = self.mamba(torch.cat([x1, x2, x3, x4], dim=0)).chunk(4, dim=0)  # batched, identical\n"
              "        x_mamba1 = _m[0] + self.skip_scale * x1\n"
              "        x_mamba2 = _m[1] + self.skip_scale * x2\n"
              "        x_mamba3 = _m[2] + self.skip_scale * x3\n"
              "        x_mamba4 = _m[3] + self.skip_scale * x4\n")]:
    assert ul.count(a) == 1, a
    ul = ul.replace(a, b)
(here / "ultralight.py").write_text("# PATCHED copy, see make_mamba_baselines.py\n" + ul, encoding="utf-8")
print("ok")
