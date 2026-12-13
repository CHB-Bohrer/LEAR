"""Check: how wrong can sigma be? And can it be estimated from the data?

Runs the default solver on the example with the stated sigma scaled by 0.6-1.4,
and estimates sigma from the data alone (variogram extrapolation) on the
example and on 3-D simulations with known sigma. Pass: sigma estimates within
TOL_EST (relative) or TOL_EST_NM (absolute), whichever is larger, of the truth,
and LEAR still reduces the error with sigma 30% off. The absolute floor is there
because when sigma is smaller than the true neighbour-to-neighbour step the
estimate errs high by a few nm (it is conservative by construction).
"""
import numpy as np
from _common import plt, save, fmt, COLORS
import lear

FACTORS = [0.6, 0.7, 0.85, 1.0, 1.15, 1.3, 1.4]
SIM_SIGMAS = [30, 60, 100, 150]
TOL_EST = 0.10
TOL_EST_NM = 4.0


def run(docs):
    obs, truth, info = lear.load_example()
    red, con = [], []
    for f in FACTORS:
        r = lear.correct(obs, sigma=100 * f, method="sign")
        e = lear.evaluate(r.corrected, truth, obs)
        red.append(e["mae_reduction_pct"]); con.append(e["contact_error"])
    raw_con = lear.evaluate(obs, truth)["contact_error"]
    est_ex, lo, hi = lear.estimate_sigma(obs, n_boot=100, return_ci=True)
    est_sim = []
    for k, s in enumerate(SIM_SIGMAS):
        o, _ = lear.simulate(n_traces=1000, n_loci=40, n_dims=3, sigma=s, seed=50 + k)
        est_sim.append(lear.estimate_sigma(o))
    est_sim = np.array(est_sim)
    truth_s = np.array(SIM_SIGMAS, float)[:, None]
    absd = np.abs(est_sim - truth_s)
    rel = absd / truth_s
    within = absd <= np.maximum(TOL_EST * truth_s, TOL_EST_NM)
    i07, i13 = FACTORS.index(0.7), FACTORS.index(1.3)
    ok = (abs(est_ex[0] - 100) / 100 < TOL_EST and np.all(within) and red[i07] > 0 and red[i13] > 0)

    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.4))
    ax[0].plot(FACTORS, red, "o-", color=COLORS["sign"], ms=3.5)
    ax[0].axvline(1, color="k", lw=0.8, ls="--")
    ax[0].set(xlabel="sigma used / true sigma", ylabel="error reduction (%)")
    ax[1].plot(FACTORS, con, "o-", color=COLORS["sign"], ms=3.5, label="corrected")
    ax[1].axhline(raw_con, color=COLORS["raw"], lw=1, label="no correction")
    ax[1].axvline(1, color="k", lw=0.8, ls="--")
    ax[1].set(xlabel="sigma used / true sigma", ylabel="contact-map error")
    ax[1].legend(fontsize=6)
    for d, mk in zip(range(3), "o^s"):
        ax[2].plot(SIM_SIGMAS, est_sim[:, d], mk, ms=3.5, color=COLORS["joint"], mfc="white" if d else None,
                   label="simulation, " + "xyz"[d])
    ax[2].errorbar([100], est_ex, yerr=[[est_ex[0] - lo[0]], [hi[0] - est_ex[0]]], fmt="D", ms=4,
                   color=COLORS["sign"], label="example data")
    ax[2].plot([0, 170], [0, 170], "k--", lw=0.8)
    ax[2].set(xlabel="true sigma (nm)", ylabel="estimated sigma (nm)", xlim=[0, 170], ylim=[0, 170])
    ax[2].legend(fontsize=6)
    fig.tight_layout()
    save(fig, docs, "sigma_robustness")
    return {"name": "sigma_robustness", "passed": bool(ok),
            "summary": f"estimate on example {est_ex[0]:.1f} nm (true 100); max sim error {100*rel.max():.1f}% ({absd.max():.1f} nm); reduction at 0.7x {red[i07]:.1f}%, 1.3x {red[i13]:.1f}%",
            "params": {"factors": FACTORS, "sim_sigmas": SIM_SIGMAS},
            "macros": {"EstExample": fmt(est_ex[0]), "EstLo": fmt(lo[0]), "EstHi": fmt(hi[0]),
                       "MaxSimErr": fmt(100 * rel.max()), "MaxSimErrNm": fmt(absd.max()), "TolEst": fmt(100 * TOL_EST, 0),
                       "TolEstNm": fmt(TOL_EST_NM, 0),
                       "RedLow": fmt(red[i07]), "RedHigh": fmt(red[i13]), "RedTrue": fmt(red[FACTORS.index(1.0)]),
                       "ConLow": fmt(con[i07], 3), "ConHigh": fmt(con[i13], 3), "ConRaw": fmt(raw_con, 3)}}
