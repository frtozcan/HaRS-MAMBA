"""Make egeunet.py from the official EGE-UNet model file (Apache-2.0, github.com/JCruan519/EGE-UNet,
models/egeunet.py) with two mechanical changes only:
  1. trunc_normal_ from torch.nn.init instead of timm (identical function; timm is not installed);
  2. forward returns logits instead of sigmoid probabilities (our losses and metrics apply the sigmoid).
"""
from pathlib import Path

here = Path(__file__).resolve().parent
src = (here / "egeunet_official.py").read_text(encoding="utf-8")
rep = [("from timm.models.layers import trunc_normal_", "from torch.nn.init import trunc_normal_"),
       ("return (torch.sigmoid(gt_pre5), torch.sigmoid(gt_pre4), torch.sigmoid(gt_pre3), torch.sigmoid(gt_pre2), "
        "torch.sigmoid(gt_pre1)), torch.sigmoid(out0)", "return (gt_pre5, gt_pre4, gt_pre3, gt_pre2, gt_pre1), out0"),
       ("            return torch.sigmoid(out0)", "            return out0")]
for a, b in rep:
    assert src.count(a) == 1, a
    src = src.replace(a, b)
(here / "egeunet.py").write_text("# PATCHED copy, see make_egeunet.py\n" + src, encoding="utf-8")
print("ok")
