"""Tables of the paper that go beyond the ablation (compare_variants.py makes Tables 5 and 6):

  * re-trained baselines on the official ISIC 2018 test set (rows of Table 3, Section 5.3), with paired
    comparisons of the ensembles (bootstrap 95% CI of the mean difference, Wilcoxon signed-rank) overall and
    on the hair-heavy, border-band and crossing-hair subsets (Section 4.4);
  * external validation on PH2 without fine-tuning (Table 7, Section 5.7);
  * inference speed, median of three sessions (Table 8).

    python paper_tables.py --root results         # from the per-image results released in this repository
    python paper_tables.py                        # from $HARS_RUNS after train_fold.py / evaluate_folds.py

Subsets: hair-heavy = 200 test images with the highest hair-heavy score (results/hair_heavy_scores.csv);
border band = 200 test images with the highest band_score; crossing hair = images with cross_score > 0
(results/border_hair_scores*.csv, made by border_hair.py).
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

from config import N_FOLDS, REPO, RUNS

MAIN = ("hars_mamba", "HaRS-Mamba")
BASELINES = [("unet", "U-Net"), ("egeunet", "EGE-UNet"), ("ultralight_vmunet", "UltraLight VM-UNet")]
PH2_ROWS = [MAIN, ("no_agss", "w/o AGSS"), ("no_synthetic_hair", "w/o synthetic hair"),
            ("no_boundary_loss", "w/o boundary loss"), ("no_deep_supervision", "w/o deep supervision")] + BASELINES


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def per_image(path, key="dice"):
    return {r["id"]: float(r[key]) for r in read(path)}


def boot_ci(d, n=10000):
    rng = np.random.default_rng(0)
    m = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def paired(a, b, ids):
    x = np.array([a[i] for i in ids]); y = np.array([b[i] for i in ids]); d = x - y
    lo, hi = boot_ci(d)
    return {"mean": d.mean(), "median": float(np.median(d)), "lo": lo, "hi": hi,
            "better": int((d > 0).sum()), "worse": int((d < 0).sum()), "p": wilcoxon(x, y).pvalue}


def fmt_p(p):
    return "< 0.0001" if p < 1e-4 else f"{p:.2g}"


def fold_stats(root, name, tag):
    ev = [json.loads((root / name / f"fold_{k}" / f"{tag}_eval.json").read_text()) for k in range(1, N_FOLDS + 1)]
    g = lambda key: np.array([e[key] for e in ev])
    return g("dice_img"), g("iou_img"), g("dice_global")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=None, help="folder holding <run>/fold_k, <run>/ensemble* (default $HARS_RUNS)")
    a = ap.parse_args()
    root = Path(a.root) if a.root else RUNS
    res = REPO / "results"
    md = []

    # ------------------------------------------------------------------ ISIC 2018: re-trained baselines
    hair = [r["id"] for r in read(res / "hair_heavy_scores.csv")][:200]
    bh = read(res / "border_hair_scores.csv")
    band = [r["id"] for r in sorted(bh, key=lambda r: -float(r["band_score"]))][:200]
    cross = [r["id"] for r in bh if float(r["cross_score"]) > 0]
    md += ["## Table 3 (re-trained rows). Official ISIC 2018 test set (1,000 images), same protocol for all models", "",
           "| Model | Held-out fold Dice | Test Dice, fold models | Test IoU, fold models | Ensemble Dice | Ensemble IoU "
           "| Dataset-wise Dice, fold models | Dataset-wise Dice, ensemble | Images with Dice < 0.5 (ensemble) |",
           "|" + "---|" * 9]
    E = {}
    for name, label in [MAIN] + BASELINES:
        if not (root / name / "ensemble" / "test_per_image.csv").exists():
            print(f"{name}: not found, skipped"); continue
        d, iou, dg = fold_stats(root, name, "test")
        val = np.array([json.loads((root / name / f"fold_{k}" / "done.json").read_text())["best_val_dice_img"]
                        for k in range(1, N_FOLDS + 1)])
        ens = json.loads((root / name / "ensemble" / "test_eval.json").read_text())
        E[name] = (per_image(root / name / "ensemble" / "test_per_image.csv"), d)
        md.append(f"| {label} | {val.mean():.4f} ± {val.std(ddof=1):.4f} | {d.mean():.4f} ± {d.std(ddof=1):.4f} "
                  f"| {iou.mean():.4f} ± {iou.std(ddof=1):.4f} | {ens['dice_img']:.4f} | {ens['iou_img']:.4f} "
                  f"| {dg.mean():.4f} | {ens['dice_global']:.4f} | {ens['n_dice_lt_0.5']} |")
    md += ["", "### HaRS-Mamba ensemble vs re-trained baseline ensembles (paired, image-wise Dice)", "",
           "| Comparison | Δ Dice mean (95% CI) / median | Better / worse | Folds better | p | Hair-heavy (n = 200) "
           f"| Border band (n = 200) | Crossing hair (n = {len(cross)}) |", "|" + "---|" * 8]
    if MAIN[0] in E:
        A, fa = E[MAIN[0]]
        ids = sorted(A)
        for name, label in BASELINES:
            if name not in E:
                continue
            B, fb = E[name]
            r = paired(A, B, ids)
            sub = []
            for s in (hair, band, cross):
                q = paired(A, B, s)
                sub.append(f"{q['mean']:+.4f} / {q['median']:+.4f}, {q['better']}/{q['worse']} ({fmt_p(q['p'])})")
            md.append(f"| HaRS-Mamba vs {label} | {r['mean']:+.4f} ({r['lo']:.4f}–{r['hi']:.4f}) / {r['median']:+.4f} "
                      f"| {r['better']} / {r['worse']} | {(fa > fb).sum()} / {N_FOLDS} | {fmt_p(r['p'])} | " + " | ".join(sub) + " |")
        if (root / "no_agss" / "ensemble" / "test_per_image.csv").exists():
            B = per_image(root / "no_agss" / "ensemble" / "test_per_image.csv")
            sub = []
            for s in (hair, band, cross):
                q = paired(A, B, s)
                sub.append(f"{q['mean']:+.4f} / {q['median']:+.4f}, {q['better']}/{q['worse']} ({fmt_p(q['p'])})")
            r = paired(A, B, ids)
            md.append(f"| HaRS-Mamba vs w/o AGSS | {r['mean']:+.4f} ({r['lo']:.4f}–{r['hi']:.4f}) / {r['median']:+.4f} "
                      f"| {r['better']} / {r['worse']} | — | {fmt_p(r['p'])} | " + " | ".join(sub) + " |")

    # ------------------------------------------------------------------ PH2
    ph2_cross_path = res / "border_hair_scores_ph2.csv"
    pc = [r["id"] for r in read(ph2_cross_path) if float(r["cross_score"]) > 0] if ph2_cross_path.exists() else []
    md += ["", "## Table 7. External validation on PH2 (200 images, no fine-tuning)", "",
           "| Model | Dice, fold models | Ensemble Dice | Ensemble IoU | Ensemble Dice, original resolution "
           f"| Δ vs HaRS-Mamba ensemble, mean (95% CI) | Better / worse | p | Crossing hair (n = {len(pc)}), Δ (p) |",
           "|" + "---|" * 9]
    P = {}
    for name, label in PH2_ROWS:
        if (root / name / "ensemble_ph2" / "ph2_per_image.csv").exists():
            P[name] = per_image(root / name / "ensemble_ph2" / "ph2_per_image.csv")
    for name, label in PH2_ROWS:
        if name not in P:
            continue
        d, iou, _ = fold_stats(root, name, "ph2")
        ens = json.loads((root / name / "ensemble_ph2" / "ph2_eval.json").read_text())
        orig = root / name / "ensemble_ph2" / "ph2_eval_origres.json"
        o = f"{json.loads(orig.read_text())['dice_img']:.4f}" if orig.exists() else "—"
        if name == MAIN[0] or MAIN[0] not in P:
            cmp_ = "— | — | — | —"
        else:
            ids = sorted(P[name])
            r = paired(P[MAIN[0]], P[name], ids)
            q = paired(P[MAIN[0]], P[name], pc) if pc else None
            cmp_ = (f"{r['mean']:+.4f} ({r['lo']:.4f}–{r['hi']:.4f}) | {r['better']} / {r['worse']} | {fmt_p(r['p'])} | "
                    + (f"{q['mean']:+.4f} ({fmt_p(q['p'])})" if q else "—"))
        md.append(f"| {label} | {d.mean():.4f} ± {d.std(ddof=1):.4f} | {ens['dice_img']:.4f} | {ens['iou_img']:.4f} | {o} | {cmp_} |")
    md += ["", "Δ = HaRS-Mamba minus the row (positive: HaRS-Mamba better)."]

    # ------------------------------------------------------------------ speed
    runs = sorted((res / "speed").glob("speed_bench_r*.json"))
    if runs:
        S = [json.loads(p.read_text()) for p in runs]
        md += ["", f"## Table 8. Inference time, ms per image at 256×256 (median of {len(S)} sessions; {S[0]['gpu']})", "",
               "| Model | Params (M) | GMAC | batch 1, fp32 (range) | batch 1, fp16 | batch 16, fp32 | batch 16, fp16 |",
               "|" + "---|" * 7]
        for name in S[0]["models"]:
            g = lambda k: [s["models"][name][k] for s in S]
            m0 = S[0]["models"][name]
            b1 = g("ms_per_image_bs1_fp32")
            md.append(f"| {name} | {m0['params_M']:.3f} | {m0['GMAC_256']:.3f} | {statistics.median(b1):.1f} "
                      f"({min(b1):.1f}–{max(b1):.1f}) | {statistics.median(g('ms_per_image_bs1_fp16')):.1f} "
                      f"| {statistics.median(g('ms_per_image_bs16_fp32')):.1f} | {statistics.median(g('ms_per_image_bs16_fp16')):.1f} |")

    text = "\n".join(md) + "\n"
    (root / "paper_tables.md").write_text(text, encoding="utf-8", newline="\n")
    print(f"-> {root / 'paper_tables.md'}")


if __name__ == "__main__":
    main()
