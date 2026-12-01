"""Baseline models re-trained under the HaRS-Mamba 5-fold protocol (same folds, data pipeline, optimiser,
schedule, early stopping and checkpoint selection).  Every model returns {"seg": logits} so that
train_fold.py / evaluate_folds.py treat it like HaRS-Mamba.  Baselines are trained with BCE + Dice and
without synthetic hair (as in their original papers).

    python train_fold.py --fold 1 --name unet --arch unet
    python train_fold.py --fold 1 --name egeunet --arch egeunet
    python train_fold.py --fold 1 --name ultralight_vmunet --arch ultralight

    unet       : U-Net (Ronneberger et al., 2015) with batch norm, 64 base channels, 4 down-sampling stages.
    egeunet    : EGE-UNet (Ruan et al., 2023), official model code; trained with its GT deep supervision.
    ultralight : UltraLight VM-UNet (Wu et al., 2025), official model code; its Mamba layers are mamba_ssm
                 v1.2.0 with the selective scan evaluated in pure PyTorch (see third_party/README.md).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _double_conv(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, in_ch=3, base=64):
        super().__init__()
        c = [base * 2 ** i for i in range(5)]                     # 64, 128, 256, 512, 1024
        self.inc = _double_conv(in_ch, c[0])
        self.downs = nn.ModuleList([_double_conv(c[i], c[i + 1]) for i in range(4)])
        self.ups = nn.ModuleList([nn.ConvTranspose2d(c[i + 1], c[i], 2, stride=2) for i in reversed(range(4))])
        self.decs = nn.ModuleList([_double_conv(c[i] * 2, c[i]) for i in reversed(range(4))])
        self.head = nn.Conv2d(c[0], 1, 1)

    def forward(self, x):
        skips = [self.inc(x)]
        for d in self.downs:
            skips.append(d(F.max_pool2d(skips[-1], 2)))
        h = skips.pop()
        for up, dec in zip(self.ups, self.decs):
            h = dec(torch.cat([skips.pop(), up(h)], 1))
        return {"seg": self.head(h)}


class EGEUNet(nn.Module):
    """EGE-UNet (Ruan et al., MICCAI 2023), official model code (third_party/egeunet.py, Apache-2.0) with the
    official settings c_list=[8,16,24,32,48,64], bridge=True, gt_ds=True.  The GT deep-supervision outputs feed
    the official GT_BceDiceLoss (weights 0.1..0.5 for gt_pre5..gt_pre1) in SegLoss."""

    def __init__(self):
        super().__init__()
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parent / "third_party"))
        from egeunet import EGEUNet as _Official
        self.net = _Official(num_classes=1, input_channels=3, c_list=[8, 16, 24, 32, 48, 64], bridge=True, gt_ds=True)

    def forward(self, x):
        gt_pre, out = self.net(x)
        return {"seg": out, "gt_ds": gt_pre} if self.training else {"seg": out}


class UltraLightVMUNet(nn.Module):
    """UltraLight VM-UNet (Wu et al., 2024), official model code (third_party/ultralight.py, MIT) with the official
    settings c_list=[8,16,24,32,48,64], split_att='fc', bridge=True.  Its Mamba layers are the verbatim
    mamba_ssm v1.2.0 module; the selective scan runs as a chunked pure-PyTorch evaluation of mamba_ssm's
    reference recurrence (third_party/scan_chunked.py, verified by check_scan.py) because the CUDA
    extension cannot be built on this machine."""

    def __init__(self):
        super().__init__()
        import sys
        from pathlib import Path
        tp = Path(__file__).resolve().parent / "third_party"
        for p in (tp / "mamba_shim", tp):
            if str(p) not in sys.path:
                sys.path.insert(0, str(p))
        from ultralight import UltraLight_VM_UNet
        self.net = UltraLight_VM_UNet(num_classes=1, input_channels=3, c_list=[8, 16, 24, 32, 48, 64],
                                      split_att="fc", bridge=True)

    def forward(self, x):
        return {"seg": self.net(x)}


BASELINES = {"unet": UNet, "egeunet": EGEUNet, "ultralight": UltraLightVMUNet}


def build_baseline(name: str) -> nn.Module:
    return BASELINES[name]()


class SegLoss(nn.Module):
    """BCE + soft Dice on the final output (same definitions as HaRSLoss' main term)."""

    def forward(self, out, mask, hair_mask=None):
        from hars.losses import bce_dice
        loss = bce_dice(out["seg"].float(), mask)
        if "gt_ds" in out:                       # EGE-UNet GT deep supervision (official weights)
            for w, g in zip((0.1, 0.2, 0.3, 0.4, 0.5), out["gt_ds"]):
                loss = loss + w * bce_dice(g.float(), mask)
        return loss, {"seg": loss.item()}
