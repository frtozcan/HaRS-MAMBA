"""Border-band hair scores of the test images (model-independent), used for the border-band and
crossing-hair subsets of Section 4.4.

The same black top-hat and long/thin component filter as the hair-heavy score in compare_variants.py, but
counted in a band of +-15 px around the ground-truth border (256 px images):
  band_score  = share of band pixels covered by long, thin dark components;
  cross_score = the same, restricted to components that reach both the lesion and the skin beyond the band
                (strands that cross the lesion border).  Images with cross_score > 0 form the crossing-hair subset.

    python border_hair.py                    # ISIC 2018 test  -> results/border_hair_scores.csv
    python border_hair.py --dataset ph2      # PH2             -> results/border_hair_scores_ph2.csv
"""
from __future__ import annotations

import argparse
import csv

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi

from config import CACHE, DATASET, REPO, SIZE
from hars.data import SkinLesionDataset


@torch.no_grad()
def scores(item, mean, std):
    rgb = (item["image"] * std + mean).clamp(0, 1)
    lum = (0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2])[None, None]
    bth = torch.zeros_like(lum)
    for k in (7, 15):
        clo = -F.max_pool2d(-F.max_pool2d(lum, k, 1, k // 2), k, 1, k // 2)
        bth = torch.maximum(bth, (clo - lum).clamp_min(0))
    m = item["mask"][None].float()
    dil = (F.max_pool2d(m, 31, 1, 15)[0, 0] > 0.5).numpy()
    ero = (-F.max_pool2d(-m, 31, 1, 15)[0, 0] > 0.5).numpy()
    gt = (m[0, 0] > 0.5).numpy()
    band = dil & ~ero
    lab, _ = ndi.label(bth[0, 0].numpy() > 0.15, structure=np.ones((3, 3)))
    kept_band = kept_cross = 0
    for j, sl in enumerate(ndi.find_objects(lab), 1):
        h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        if max(h, w) < 20:
            continue
        comp = lab[sl] == j
        if comp.sum() / (h * w) < 0.35:
            kb = int((comp & band[sl]).sum())
            kept_band += kb
            if (comp & gt[sl]).any() and (comp & ~dil[sl]).any():
                kept_cross += kb
    nb = max(int(band.sum()), 1)
    return kept_band / nb, kept_cross / nb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=DATASET)
    a = ap.parse_args()
    ds = SkinLesionDataset(CACHE, a.dataset, SIZE, "test", train=False)
    out = REPO / "results" / ("border_hair_scores.csv" if a.dataset == DATASET else f"border_hair_scores_{a.dataset}.csv")
    rows = []
    for i in range(len(ds)):
        it = ds[i]
        b, c = scores(it, ds.mean, ds.std)
        rows.append((it["id"], b, c))
    with open(out, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["id", "band_score", "cross_score"])
        wr.writerows(rows)
    print(f"{len(rows)} images, {sum(r[2] > 0 for r in rows)} with border-crossing hair -> {out}")


if __name__ == "__main__":
    main()
