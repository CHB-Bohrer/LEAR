"""Check: the vectorized search reproduces the original 2023 script.

The example data ship with the corrections the original script produced
(sigma = 100 nm). We run lear's ``greedy`` solver (same algorithm, vectorized
over loci, incremental variance updates) and compare error, contact map and
run time.
"""
import time
import numpy as np
from _common import plt, save, fmt, COLORS
import lear

TOL_MAE_NM = 1.0          # mean absolute error within 1 nm of the original's
TOL_CONTACT = 0.003       # contact-map error within 0.003 of the original's
ORIGINAL_MINUTES = 60     # user guide: about one hour on a laptop for this data set


def run(docs):
    obs, truth, info = lear.load_example()
    orig = info["lear_original"]
    t = time.time()
    r = lear.correct(obs, method="greedy", seed=0)
    secs = time.time() - t
    e_raw, e_orig, e_new = (lear.evaluate(x, truth) for x in (obs, orig, r.corrected))
    d_mae = abs(e_new["mae"] - e_orig["mae"])
    d_con = abs(e_new["contact_error"] - e_orig["contact_error"])
    ok = d_mae < TOL_MAE_NM and d_con < TOL_CONTACT
    # per-locus agreement of the corrections themselves
    d_o = orig.positions - obs.positions
    corr = np.corrcoef(np.nan_to_num(d_o.ravel()), np.nan_to_num(r.delta.ravel()))[0, 1]

    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.4))
    err = lambda x: np.abs(x.positions - truth.positions).ravel()
    bins = np.arange(0, 400, 10)
    for x, lab, c in ((obs, "raw", COLORS["raw"]), (orig, "original script", COLORS["original"]),
                      (r.corrected, "lear greedy", COLORS["sign"])):
        ax[0].hist(err(x), bins, histtype="step", density=True, color=c, label=lab, lw=1.2)
    ax[0].set(xlabel="|error| (nm)", ylabel="density", title="Localization error")
    ax[0].legend(fontsize=7)
    m = np.isfinite(d_o.ravel()) & (d_o.ravel() != 0)
    ax[1].plot(d_o.ravel()[m], r.delta.ravel()[m], ".", ms=1, alpha=0.3, color=COLORS["sign"])
    lim = [-250, 250]
    ax[1].plot(lim, lim, "k--", lw=0.8)
    ax[1].set(xlim=lim, ylim=lim, xlabel="original correction (nm)", ylabel="lear greedy correction (nm)",
              title=f"Corrections agree (r = {corr:.2f})")
    ct, co, cn = (lear.contact_frequency(x) for x in (truth, orig, r.corrected))
    iu = np.triu_indices(ct.shape[0], 1)
    ax[2].plot(ct[iu], co[iu], ".", ms=2, color=COLORS["original"], label="original")
    ax[2].plot(ct[iu], cn[iu], ".", ms=1.5, color=COLORS["sign"], label="lear greedy")
    ax[2].plot([0, 1], [0, 1], "k--", lw=0.8)
    ax[2].set(xlim=[0.4, 1], ylim=[0.4, 1], xlabel="true contact frequency", ylabel="corrected",
              title="Contact frequencies (<150 nm)")
    ax[2].legend(fontsize=7)
    fig.tight_layout()
    save(fig, docs, "original_equivalence")
    return {"name": "original_equivalence", "passed": bool(ok),
            "summary": f"MAE {e_new['mae']:.2f} vs original {e_orig['mae']:.2f} nm; contact error {e_new['contact_error']:.4f} vs {e_orig['contact_error']:.4f}; {secs:.0f} s",
            "params": {"method": "greedy", "seed": 0, "sigma": 100},
            "macros": {"RawMae": fmt(e_raw["mae"]), "OrigMae": fmt(e_orig["mae"]), "NewMae": fmt(e_new["mae"]),
                       "OrigContact": fmt(e_orig["contact_error"], 3), "NewContact": fmt(e_new["contact_error"], 3),
                       "RawContact": fmt(e_raw["contact_error"], 3),
                       "Seconds": fmt(secs, 0), "Speedup": fmt(ORIGINAL_MINUTES * 60 / secs, 0),
                       "Corr": fmt(corr, 2), "TolMae": fmt(TOL_MAE_NM), "TolContact": fmt(TOL_CONTACT, 3)}}
