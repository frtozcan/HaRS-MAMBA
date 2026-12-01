"""Reproduce the experiments of the paper: 5 folds of HaRS-Mamba, of the four ablation variants and of the three
re-trained baselines, test-set evaluation (and PH2 if its cache exists), statistics and tables.  Finished folds
are skipped, so the script can be restarted at any time.

    python run_experiments.py                       # everything (about 8 x 15-20 h on one laptop GPU)
    python run_experiments.py hars_mamba            # only the main model
    python run_experiments.py unet egeunet          # selected runs
"""
from __future__ import annotations

import subprocess
import sys

from config import CACHE, N_FOLDS, SIZE, run_dir

VARIANTS = {
    "hars_mamba": [],
    "no_synthetic_hair": ["--synthetic-hair", "0"],
    "no_agss": ["--no-artifact"],
    "no_boundary_loss": ["--no-boundary"],
    "no_deep_supervision": ["--no-deep-sup"],
    "unet": ["--arch", "unet"],
    "egeunet": ["--arch", "egeunet"],
    "ultralight_vmunet": ["--arch", "ultralight"],
}


def run(*args):
    print(">", " ".join(args), flush=True)
    subprocess.run([sys.executable, *args], check=True)


def main():
    names = sys.argv[1:] or list(VARIANTS)
    ph2 = (CACHE / f"ph2_{SIZE}").exists()
    for name in names:
        for k in range(1, N_FOLDS + 1):
            if not (run_dir(name) / f"fold_{k}" / "done.json").exists():
                run("train_fold.py", "--fold", str(k), "--name", name, *VARIANTS[name])
        run("evaluate_folds.py", "--name", name)
        if ph2:
            run("evaluate_folds.py", "--name", name, "--dataset", "ph2")
    if "hars_mamba" in names:
        run("paper_stats.py", "--name", "hars_mamba")
    if all((run_dir(n) / "ensemble" / "test_per_image.csv").exists() for n in ("hars_mamba", "no_agss")):
        run("compare_variants.py")
        run("paper_tables.py")


if __name__ == "__main__":
    main()
