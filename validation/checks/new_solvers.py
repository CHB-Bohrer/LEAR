"""Check: the overnight non-gradient approaches against sign descent on three data sets.

Data sets: the real example (homogeneous sigma 100 nm), the same truth with
per-localization sigma spread 0.6 (log-normal), a 1-D simulation with
domains (1200 traces x 40 loci, sigma 80 nm, spread 0.5), and the same
simulation with per-cell compaction spread 0.4 (as measured in the real data). For each: % reduction
of the mean absolute error, contact-map error, distance spread / true.
Approaches: sign descent (default), the original random search, an ensemble of
independent random searches (average of ENSEMBLE runs; real example only, for
time), GEB, scale-mixture GEB (``gebm``), calibrated GEB (``gebc``: gebm's
direction, LEAR's size) and the hybrid (average of sign and gebc).
Pass: gebc keeps the distance spread within VAR_TOL of 1 on every data set
(the point of the calibration); the hybrid beats sign descent on MAE on every
data set with a contact-map error no worse than sign's + TOL_CONTACT.
"""
import time
import numpy as np
from _common import plt, save, fmt, COLORS
import lear

ENSEMBLE = 4
VAR_TOL = 0.1
TOL_CONTACT = 0.002
METHODS = ["sign", "greedy", "greedy_ens", "geb", "gebm", "gebc", "hybrid"]
LABEL = {"sign": "sign descent", "greedy": "random search", "greedy_ens": f"random search x{ENSEMBLE}",
         "geb": "Gaussian EB", "gebm": "scale-mixture GEB", "gebc": "calibrated GEB", "hybrid": "hybrid"}
CASES = ["real", "spread", "sim", "compact"]


def data():
    obs, truth, _ = lear.load_example()
    het = lear.add_noise(truth, sigma=100, sigma_spread=0.6, seed=3)
    o3, t3 = lear.simulate(n_traces=1200, n_loci=40, n_dims=1, sigma=80, sigma_spread=0.5,
                           domains=[(5, 18), (22, 36)], seed=11)
    o4, t4 = lear.simulate(n_traces=1200, n_loci=40, n_dims=1, sigma=80, sigma_spread=0.5,
                           domains=[(5, 18), (22, 36)], compaction_spread=0.4, seed=11)
    return {"real": (obs, truth), "spread": (het, truth), "sim": (o3, t3), "compact": (o4, t4)}


def run(docs):
    rows = {}
    for case, (obs, truth) in data().items():
        for m in METHODS:
            if m == "greedy_ens" and case != "real":
                continue
            t = time.time()
            r = (lear.correct(obs, method="greedy", n_runs=ENSEMBLE) if m == "greedy_ens"
                 else lear.correct(obs, method=m))
            e = lear.evaluate(r.corrected, truth, obs)
            rows[(case, m)] = dict(e, seconds=time.time() - t)
    var_ok = all(abs(rows[(c, "gebc")]["variance_ratio"] - 1) <= VAR_TOL for c in CASES)
    hyb_ok = all(rows[(c, "hybrid")]["mae_reduction_pct"] > rows[(c, "sign")]["mae_reduction_pct"]
                 and rows[(c, "hybrid")]["contact_error"] <= rows[(c, "sign")]["contact_error"] + TOL_CONTACT
                 for c in CASES)

    fig, ax = plt.subplots(3, 1, figsize=(7.2, 6.4))
    w = 0.11
    for k, (key, yl) in enumerate([("mae_reduction_pct", "error reduction (%)"),
                                    ("contact_error", "contact-map error"), ("variance_ratio", "distance spread / true")]):
        for i, m in enumerate(METHODS):
            xs = [ci + (i - 3) * w for ci, c in enumerate(CASES) if (c, m) in rows]
            ys = [rows[(c, m)][key] for c in CASES if (c, m) in rows]
            ax[k].bar(xs, ys, w, color=COLORS.get(m, "#888"), label=LABEL[m])
        ax[k].set_xticks(range(4), ["real", "real, varied errors", "simulation", "simulation, varied compaction"])
        ax[k].set(ylabel=yl)
    ax[2].axhline(1, color="k", lw=0.8, ls="--"); ax[2].set_ylim(0.6, 1.1)
    ax[0].legend(fontsize=6, ncol=4, loc="upper left")
    ax[0].set_ylim(0, 70)
    fig.tight_layout()
    save(fig, docs, "new_solvers")

    macros = {"Ensemble": ENSEMBLE, "VarTol": fmt(VAR_TOL, 2), "TolContact": fmt(TOL_CONTACT, 3)}
    for (c, m), v in rows.items():
        key = c.capitalize() + m.replace("_", " ").title().replace(" ", "")
        macros[f"{key}Red"] = fmt(v["mae_reduction_pct"], 1)
        macros[f"{key}Contact"] = fmt(v["contact_error"], 3)
        macros[f"{key}Var"] = fmt(v["variance_ratio"], 2)
        macros[f"{key}Sec"] = fmt(v["seconds"], 1)
    summ = "; ".join(f"{c}/{m}: {v['mae_reduction_pct']:.1f}% c={v['contact_error']:.3f} v={v['variance_ratio']:.2f}"
                     for (c, m), v in rows.items())
    return {"name": "new_solvers", "passed": bool(var_ok and hyb_ok), "summary": summ,
            "params": {"ensemble": ENSEMBLE, "var_tol": VAR_TOL, "tol_contact": TOL_CONTACT}, "macros": macros}
