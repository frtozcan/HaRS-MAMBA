"""Inference speed (Table 8): 256x256 input, float32 and float16 autocast, batch 1 and batch 16;
50 warm-up passes, then 5 repeats of 200 passes; the median repeat is reported in ms per image.
Run it on an idle GPU; the paper reports the median of three sessions (results/speed/speed_bench_r{1,2,3}.json).

    python speed_bench.py results/speed/speed_bench_r1.json
"""
from __future__ import annotations

import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch

from config import REPO, SIZE
from hars import build_model, count_parameters


def gpu_state():
    try:
        q = "utilization.gpu,temperature.gpu,clocks.sm,memory.used"
        return subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"],
                              capture_output=True, text=True).stdout.strip()
    except Exception as e:                                   # noqa: BLE001
        return str(e)


@torch.no_grad()
def bench(model, bs, half, dev):
    x = torch.randn(bs, 3, SIZE, SIZE, device=dev)

    def run():
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=half):
            model(x)
    for _ in range(50):
        run()
    reps = []
    for _ in range(5):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        for _ in range(200):
            run()
        torch.cuda.synchronize()
        reps.append((time.perf_counter() - t0) / 200 * 1000 / bs)
    return statistics.median(reps), reps


def gmac(model, dev):
    from torch.utils.flop_counter import FlopCounterMode
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        model(torch.randn(1, 3, SIZE, SIZE, device=dev))
    return fc.get_total_flops() / 2e9


def main():
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "results" / "speed" / "speed_bench.json"
    dev = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    models = {"HaRS-Mamba": build_model("base")}
    w = REPO / "weights" / "hars_mamba_fold1.pt"
    if w.exists():
        models["HaRS-Mamba"].load_state_dict(torch.load(w, map_location="cpu", weights_only=False)["model"])
    from baselines import BASELINES, build_baseline
    for name in BASELINES:
        models[name] = build_baseline(name)
    out = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "gpu_state_before": gpu_state(),
           "time": time.strftime("%Y-%m-%d %H:%M:%S"), "models": {}}
    for name, m in models.items():
        m = m.to(dev).eval()
        r = {"params_M": count_parameters(m) / 1e6, "GMAC_256": gmac(m, dev)}
        for bs in (1, 16):
            for half in (False, True):
                med, reps = bench(m, bs, half, dev)
                r[f"ms_per_image_bs{bs}_{'fp16' if half else 'fp32'}"] = round(med, 3)
                r[f"reps_bs{bs}_{'fp16' if half else 'fp32'}"] = [round(v, 3) for v in reps]
        r["gpu_state_after"] = gpu_state()
        out["models"][name] = r
        print(name, {k: v for k, v in r.items() if not k.startswith("reps")}, flush=True)
        m.cpu(); torch.cuda.empty_cache()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"-> {out_path}")


if __name__ == "__main__":
    main()
