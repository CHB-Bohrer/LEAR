"""Check: compare the optimization approaches on the example data.

Same data and sigma (100 nm) for every solver. Ground truth gives the mean
absolute localization error (MAE), the error of the contact map (fraction of
traces with |dx| < 150 nm, mean over locus pairs), the spread of distances
relative to the truth (1 = right) and the run time on this machine.
Pass: the default solver is at least as good as the original script on both
MAE and contact map (within tolerance) and runs at least 50x faster.
"""
import time
import numpy as np
from _common import plt, save, fmt, COLORS
import lear
from lear.backend import resolve_device

METHODS = ["greedy", "sign", "adam", "lbfgs", "joint", "geb", "gebm", "gebc", "hybrid"]
DEFAULT = "sign"
TOL_MAE_NM = 0.5
TOL_CONTACT = 0.002
MIN_SPEEDUP = 50
ORIGINAL_SECONDS = 3600
LABEL = {"original": "original script", "greedy": "greedy (vectorized)", "sign": "sign descent",
         "adam": "Adam", "lbfgs": "L-BFGS", "joint": "joint (all loci)", "geb": "Gaussian EB", "gebc": "calibrated GEB", "gebm": "scale-mixture GEB", "hybrid": "hybrid", "raw": "no correction"}


def run(docs):
    obs, truth, info = lear.load_example()
    rows = {"raw": dict(lear.evaluate(obs, truth), seconds=0.0),
            "original": dict(lear.evaluate(info["lear_original"], truth), seconds=ORIGINAL_SECONDS)}
    for m in METHODS:
        t = time.time()
        r = lear.correct(obs, method=m, device="auto")
        rows[m] = dict(lear.evaluate(r.corrected, truth), seconds=time.time() - t)
    d, o = rows[DEFAULT], rows["original"]
    ok = (d["mae"] <= o["mae"] + TOL_MAE_NM and d["contact_error"] <= o["contact_error"] + TOL_CONTACT
          and ORIGINAL_SECONDS / d["seconds"] >= MIN_SPEEDUP)

    names = ["raw", "original"] + METHODS
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 3.2))
    y = np.arange(len(names))[::-1]
    for k, (key, xl) in enumerate([("mae", "mean |error| (nm)"), ("contact_error", "contact-map error"),
                                    ("variance_ratio", "distance spread / true")]):
        vals = [rows[n][key] for n in names]
        ax[k].barh(y, vals, color=[COLORS.get(n, "#888") for n in names])
        ax[k].set(xlabel=xl)
        ax[k].set_yticks(y, [LABEL[n] for n in names] if k == 0 else [])
        for yy, v in zip(y, vals):   # value at the bar's end; on the spread panel, past the reference line at 1
            xt = max(v, 1.0) + 0.015 if k == 2 else v
            ax[k].text(xt, yy, f" {v:.3g}", va="center", ha="left", fontsize=6)
    ax[2].axvline(1, color="k", lw=0.8, ls="--")
    ax[0].set_xlim(40, 85); ax[2].set_xlim(0.6, 1.75)
    fig.tight_layout()
    save(fig, docs, "solver_benchmark")

    macros = {"Default": DEFAULT, "Device": str(resolve_device("auto")), "TolMae": fmt(TOL_MAE_NM),
              "TolContact": fmt(TOL_CONTACT, 3), "MinSpeedup": MIN_SPEEDUP}
    for n in names:
        key = n.capitalize().replace("_", "")
        macros[f"{key}Mae"] = fmt(rows[n]["mae"])
        macros[f"{key}Contact"] = fmt(rows[n]["contact_error"], 3)
        macros[f"{key}Var"] = fmt(rows[n]["variance_ratio"], 2)
        macros[f"{key}Sec"] = fmt(rows[n]["seconds"], 1)
        macros[f"{key}Red"] = fmt(100 * (1 - rows[n]["mae"] / rows["raw"]["mae"]), 1)
    return {"name": "solver_benchmark", "passed": bool(ok),
            "summary": "; ".join(f"{n}: {rows[n]['mae']:.1f} nm / {rows[n]['contact_error']:.3f} / {rows[n]['seconds']:.1f}s" for n in names[1:]),
            "params": {"methods": METHODS, "sigma": 100, "device": str(resolve_device("auto"))}, "macros": macros}
