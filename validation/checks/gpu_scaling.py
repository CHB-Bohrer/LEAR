"""Check (run on a GPU machine): run time versus data size, CPU and GPU.

Times the default solver (sign descent), the hybrid (sign + calibrated
scale-mixture GEB) and the original search (greedy) on
simulated 1-D data sets of growing size, on the CPU and, when one is visible,
on the GPU. Records the results; passes if every run finished and the GPU
version (if present) agrees with the CPU version to within 0.5 nm MAE.
Run with:  python validation/run.py gpu_scaling   (commit docs/generated + docs/figures)
"""
import time
import numpy as np
from _common import plt, save, fmt, COLORS
import lear
from lear.backend import resolve_device, describe

SIZES = [(500, 40), (2000, 40), (5000, 60), (10000, 100)]
GREEDY_MAX = 2000      # greedy is O(n_traces) iterations: only time it on the small sets


def run(docs):
    gpu = resolve_device("auto")
    has_gpu = gpu.type != "cpu"
    rows = []
    agree = []
    for n, L in SIZES:
        obs, truth = lear.simulate(n_traces=n, n_loci=L, n_dims=1, sigma=80, sigma_spread=0.5, seed=n)
        row = {"n": n, "L": L}
        t = time.time(); rc = lear.correct(obs, method="sign", device="cpu"); row["cpu"] = time.time() - t
        if has_gpu:
            lear.correct(obs.subset(traces=slice(0, 50)), method="sign", device=str(gpu))   # warm-up
            t = time.time(); rg = lear.correct(obs, method="sign", device=str(gpu)); row["gpu"] = time.time() - t
            agree.append(abs(lear.localization_error(rg.corrected, truth)["mae"] - lear.localization_error(rc.corrected, truth)["mae"]))
        t = time.time(); hc = lear.correct(obs, method="hybrid", device="cpu"); row["hyb_cpu"] = time.time() - t
        if has_gpu:
            t = time.time(); hg = lear.correct(obs, method="hybrid", device=str(gpu)); row["hyb_gpu"] = time.time() - t
            agree.append(abs(lear.localization_error(hg.corrected, truth)["mae"] - lear.localization_error(hc.corrected, truth)["mae"]))
        if n <= GREEDY_MAX:
            t = time.time(); lear.correct(obs, method="greedy"); row["greedy"] = time.time() - t
        rows.append(row)
    ok = (not agree) or max(agree) < 0.5
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    x = [r["n"] * r["L"] for r in rows]
    ax.plot(x, [r["cpu"] for r in rows], "o-", color=COLORS["sign"], ms=3.5, label="sign, CPU")
    if has_gpu:
        ax.plot(x, [r["gpu"] for r in rows], "o-", color=COLORS["joint"], ms=3.5, label=f"sign, GPU")
    ax.plot(x, [r["hyb_cpu"] for r in rows], "^-", color=COLORS["hybrid"], ms=3.5, label="hybrid, CPU")
    if has_gpu:
        ax.plot(x, [r["hyb_gpu"] for r in rows], "^-", color="#7a3b2e", ms=3.5, label="hybrid, GPU")
    gx = [r["n"] * r["L"] for r in rows if "greedy" in r]
    ax.plot(gx, [r["greedy"] for r in rows if "greedy" in r], "s--", color=COLORS["greedy"], ms=3.5, label="greedy, CPU")
    ax.set(xscale="log", yscale="log", xlabel="traces x loci", ylabel="seconds", title=describe()[:60])
    ax.legend(fontsize=6)
    fig.tight_layout()
    save(fig, docs, "gpu_scaling")
    big = rows[-1]
    return {"name": "gpu_scaling", "passed": bool(ok),
            "summary": "; ".join(f"{r['n']}x{r['L']}: cpu {r['cpu']:.1f}s" + (f", gpu {r['gpu']:.1f}s" if 'gpu' in r else "") for r in rows),
            "params": {"sizes": SIZES, "device": str(gpu)},
            "macros": {"Device": describe().split(":")[0].replace("_", " "), "BigN": big["n"], "BigL": big["L"],
                       "BigCpu": fmt(big["cpu"], 1), "BigGpu": fmt(big.get("gpu", float("nan")), 1) if has_gpu else "n/a",
                       "HasGpu": "yes" if has_gpu else "no",
                       "BigHybCpu": fmt(big["hyb_cpu"], 1),
                       "BigHybGpu": fmt(big.get("hyb_gpu", float("nan")), 1) if has_gpu else "n/a"}}
