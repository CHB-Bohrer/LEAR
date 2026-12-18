"""Check: known structure -> simulated measurement -> LEAR -> recovered structure.

3-D confined Gaussian chains with two domains, uneven per-localization errors
(sigma 80 nm, log-normal spread 0.5), 20% missing localizations. We compare the
true, raw and corrected mean distance versus genomic separation (with bootstrap
error bars over traces) and contact maps, and check that the Bayesian solver's
reported per-localization uncertainty is calibrated.
"""
import numpy as np
from _common import plt, save, fmt, COLORS
import lear

N_TRACES, N_LOCI, SIGMA, SPREAD, SEED = 1500, 40, 80.0, 0.5, 11
DOMAINS = [(5, 18), (22, 36)]
THRESH = 120.0
TOL_VAR = 0.05          # distance spread within 5% of the truth (sign)
MAX_CONTACT_FRAC = 0.4  # corrected contact error at most 40% of the raw one (sign)
TOL_Z = 0.1             # GEB z-scores have standard deviation 1 +- 0.1
BOOT = 100


def mean_dist_by_sep(t, idx=None):
    D = lear.metrics.distances(t.positions if idx is None else t.positions[idx])
    L = D.shape[1]
    return np.array([np.nanmean(np.concatenate([D[:, i, i + s] for i in range(L - s)])) for s in range(1, L)])


def run(docs):
    obs, truth = lear.simulate(n_traces=N_TRACES, n_loci=N_LOCI, n_dims=3, sigma=SIGMA, sigma_spread=SPREAD,
                               domains=DOMAINS, detection=0.8, seed=SEED)
    r_s = lear.correct(obs, method="sign")
    r_g = lear.correct(obs, method="geb")
    r_h = lear.correct(obs, method="hybrid")
    e = {k: lear.evaluate(x, truth, obs, THRESH) for k, x in (("raw", obs), ("sign", r_s.corrected), ("geb", r_g.corrected),
                                                              ("hybrid", r_h.corrected))}
    z = (r_g.corrected.positions - truth.positions) / r_g.sigma_after
    zsd = float(np.nanstd(z))
    ok = (abs(e["sign"]["variance_ratio"] - 1) < TOL_VAR and
          e["sign"]["contact_error"] < MAX_CONTACT_FRAC * e["raw"]["contact_error"] and abs(zsd - 1) < TOL_Z)

    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(1, 6, figsize=(9.6, 2.5), gridspec_kw={"width_ratios": [1.5, 1, 1, 1, 1, 0.06]})
    s = np.arange(1, N_LOCI)
    for t, lab, c in ((truth, "truth", "k"), (obs, "raw", COLORS["raw"]), (r_s.corrected, "LEAR (sign)", COLORS["sign"]),
                      (r_g.corrected, "Gaussian EB", COLORS["geb"]), (r_h.corrected, "hybrid", COLORS["hybrid"])):
        m = mean_dist_by_sep(t)
        bs = np.array([mean_dist_by_sep(t, rng.integers(0, N_TRACES, N_TRACES)) for _ in range(BOOT // 5)])
        ax[0].errorbar(s, m, yerr=2 * bs.std(0), color=c, lw=1, label=lab, capsize=0, elinewidth=0.6)
    ax[0].set(xlabel="genomic separation (loci)", ylabel="mean 3-D distance (nm)")
    ax[0].legend(fontsize=6)
    for k, (t, ttl) in enumerate(((truth, "true"), (obs, f"raw (err {e['raw']['contact_error']:.3f})"),
                                  (r_s.corrected, f"LEAR (err {e['sign']['contact_error']:.3f})"),
                                  (r_h.corrected, f"hybrid (err {e['hybrid']['contact_error']:.3f})"))):
        im = ax[k + 1].imshow(lear.contact_frequency(t, THRESH), vmin=0, vmax=1, cmap="magma_r")
        ax[k + 1].set(title=ttl, xticks=[], yticks=[])
    fig.colorbar(im, cax=ax[5], label=f"contact freq. (<{THRESH:.0f} nm)")
    fig.tight_layout()
    save(fig, docs, "ground_truth_recovery")
    return {"name": "ground_truth_recovery", "passed": bool(ok),
            "summary": (f"MAE raw {e['raw']['mae']:.1f} -> sign {e['sign']['mae']:.1f} / geb {e['geb']['mae']:.1f} nm; "
                        f"contact err {e['raw']['contact_error']:.3f} -> {e['sign']['contact_error']:.3f} / {e['geb']['contact_error']:.3f}; "
                        f"spread {e['sign']['variance_ratio']:.3f}; GEB z sd {zsd:.3f}"),
            "params": {"n_traces": N_TRACES, "n_loci": N_LOCI, "sigma": SIGMA, "spread": SPREAD, "seed": SEED, "domains": DOMAINS},
            "macros": {"RawMae": fmt(e["raw"]["mae"]), "SignMae": fmt(e["sign"]["mae"]), "GebMae": fmt(e["geb"]["mae"]),
                       "RawContact": fmt(e["raw"]["contact_error"], 3), "SignContact": fmt(e["sign"]["contact_error"], 3),
                       "GebContact": fmt(e["geb"]["contact_error"], 3),
                       "HybridMae": fmt(e["hybrid"]["mae"]), "HybridContact": fmt(e["hybrid"]["contact_error"], 3),
                       "HybridVar": fmt(e["hybrid"]["variance_ratio"], 3), "SignVar": fmt(e["sign"]["variance_ratio"], 3),
                       "GebVar": fmt(e["geb"]["variance_ratio"], 3), "RawVar": fmt(e["raw"]["variance_ratio"], 3),
                       "ZSd": fmt(zsd, 3), "Traces": N_TRACES, "Loci": N_LOCI, "Sigma": fmt(SIGMA, 0), "Spread": fmt(SPREAD),
                       "Thresh": fmt(THRESH, 0), "TolVar": fmt(100 * TOL_VAR, 0), "MaxContactFrac": fmt(MAX_CONTACT_FRAC),
                       "TolZ": fmt(TOL_Z)}}
