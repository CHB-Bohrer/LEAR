"""Check: using each localization's own uncertainty helps.

The example's true structures get new localization errors whose size differs
from spot to spot (log-normal spread s; s = 0 means all equal, s = 0.9 means
spots differ by factors of about 6 either way), always with the same mean
error variance (sigma = 100 nm). Each solver is run twice: once told every
localization's sigma, once told only the average. Pass: with uneven errors
(s >= 0.3) knowing the per-localization sigma lowers the error for both the
default LEAR solver and the Bayesian one.
"""
import numpy as np
from _common import plt, save, fmt, COLORS
import lear

SPREADS = [0.0, 0.3, 0.6, 0.9]
SIGMA = 100.0
METHODS = ["sign", "geb"]
MIN_GAIN_PCT = 2.0     # percentage points of MAE reduction gained, at every spread >= 0.3


def run(docs):
    _, truth, _ = lear.load_example()
    res = {m: {"per": [], "mean": []} for m in METHODS}
    raw = []
    for k, s in enumerate(SPREADS):
        o = lear.add_noise(truth, sigma=SIGMA, sigma_spread=s, seed=100 + k)
        raw.append(lear.localization_error(o, truth)["mae"])
        rms = float(np.sqrt(np.nanmean(o.sigma ** 2)))
        for m in METHODS:
            for kind, sg in (("per", None), ("mean", rms)):
                r = lear.correct(o, sigma=sg, method=m)
                res[m][kind].append(lear.evaluate(r.corrected, truth, o)["mae_reduction_pct"])
    gains = {m: np.array(res[m]["per"]) - np.array(res[m]["mean"]) for m in METHODS}
    ok = all(np.all(gains[m][1:] >= MIN_GAIN_PCT) for m in METHODS)

    fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.5))
    for m, ls in zip(METHODS, ["-", "--"]):
        c = COLORS[m]
        ax[0].plot(SPREADS, res[m]["per"], "o" + ls, color=c, ms=3.5, label=f"{m}: per-localization sigma")
        ax[0].plot(SPREADS, res[m]["mean"], "s" + ls, color=c, ms=3.5, mfc="white", label=f"{m}: average sigma only")
    ax[0].set(xlabel="spread of localization errors s", ylabel="error reduction (%)")
    ax[0].legend(fontsize=6)
    o = lear.add_noise(truth, sigma=SIGMA, sigma_spread=0.6, seed=102)
    r = lear.correct(o, method="sign")
    sg = o.sigma.ravel(); before = np.abs(o.positions - truth.positions).ravel(); after = np.abs(r.corrected.positions - truth.positions).ravel()
    m_ = np.isfinite(sg)
    edges = np.quantile(sg[m_], np.linspace(0, 1, 9))
    mid = 0.5 * (edges[1:] + edges[:-1])
    b = [np.mean(before[m_][(sg[m_] >= lo) & (sg[m_] < hi)]) for lo, hi in zip(edges[:-1], edges[1:])]
    a = [np.mean(after[m_][(sg[m_] >= lo) & (sg[m_] < hi)]) for lo, hi in zip(edges[:-1], edges[1:])]
    ax[1].plot(mid, b, "o-", color=COLORS["raw"], ms=3, label="before")
    ax[1].plot(mid, a, "o-", color=COLORS["sign"], ms=3, label="after (sign, per-localization)")
    ax[1].set(xscale="log", xlabel="localization's own sigma (nm)", ylabel="mean |error| (nm)", title="s = 0.6")
    from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter
    ax[1].xaxis.set_major_locator(FixedLocator([25, 50, 100, 200, 400]))
    ax[1].xaxis.set_major_formatter(ScalarFormatter())
    ax[1].xaxis.set_minor_locator(NullLocator())
    ax[1].legend(fontsize=6)
    fig.tight_layout()
    save(fig, docs, "per_localization_uncertainty")
    i6 = SPREADS.index(0.6)
    return {"name": "per_localization_uncertainty", "passed": bool(ok),
            "summary": " | ".join(f"{m}: gain {', '.join(f'{g:.1f}' for g in gains[m])} pts" for m in METHODS),
            "params": {"spreads": SPREADS, "sigma": SIGMA, "seeds": [100 + k for k in range(len(SPREADS))]},
            "macros": {"SignPerSix": fmt(res["sign"]["per"][i6]), "SignMeanSix": fmt(res["sign"]["mean"][i6]),
                       "GebPerSix": fmt(res["geb"]["per"][i6]), "GebMeanSix": fmt(res["geb"]["mean"][i6]),
                       "SignGainNine": fmt(gains["sign"][-1]), "GebGainNine": fmt(gains["geb"][-1]),
                       "SignZero": fmt(res["sign"]["per"][0]), "MinGain": fmt(MIN_GAIN_PCT), "Sigma": fmt(SIGMA, 0)}}
