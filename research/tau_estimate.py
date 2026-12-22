"""Does the way tau is estimated matter? (decision D018)

tau_aj is the uncertainty of the variance target mu_aj in the LEAR objective; 1/tau^2 weights each partner j.
The original script estimated it with 500 noise draws and noted "maybe this should be bootstrapped instead".
Three estimates are compared here, each with sign descent (the default solver):

  noise     the package's closed form: (4 sum (d - mean)^2 s^2 + 2 sum s^4) / c^2. The spread of
            Var[d + e] - mean(s^2) over fresh draws of the target's error e, with the measured d held fixed.
  debiased  the same, but (d - mean)^2 already contains the target's own error once, so its expectation s^2 is
            removed: (4 sum (d - mean)^2 s^2 - 2 sum s^4) / c^2. This is the variance of the target around the
            value the corrected traces should reach.
  sampling  what a bootstrap over traces measures: the trace-to-trace sampling variance of the target,
            Var_n[(d - mean)^2 - s^2] / c (the large-sample limit of resampling traces; checked below against an
            actual bootstrap). It includes the spread of the structure itself, so it grows as V^2 with the
            distance variance V and down-weights far partners much more strongly than the other two (which grow as V).

Run from this folder with the package installed:  python tau_estimate.py [n_seeds]
Each case is drawn n_seeds times (default 5); differences are paired within a seed.
"""
import sys
import time
import warnings

import numpy as np

import lear
import lear.moments as M
import lear.solvers.gradient as G

warnings.filterwarnings("ignore")
KINDS = ("noise", "debiased", "sampling")
_original = M.pair_stats
_kind = {"now": "noise"}


def tau2(st, X, S2, targets, joint, kind):
    m, c = st.mask, np.maximum(st.count, 1)
    dev = np.where(m, st.D - st.D.sum(0) / c, 0.0)
    rows = np.arange(X.shape[1]) if targets is None else np.asarray(targets)
    S2z = np.where(np.isnan(X), 0.0, S2)
    s2n = np.where(m, S2z[:, rows, None], 0.0)
    if joint:
        s2n = s2n + np.where(m, S2z[:, None, :], 0.0)
    if kind == "debiased":
        t2 = (4 * (dev ** 2 * s2n).sum(0) - 2 * (s2n ** 2).sum(0)) / c ** 2
    else:
        q = np.where(m, dev ** 2 - s2n, 0.0)
        t2 = (np.where(m, q - q.sum(0) / c, 0.0) ** 2).sum(0) / c ** 2
    return np.maximum(t2, 1e-12)


def pair_stats(X, S2, window=25, min_pairs=10, targets=None, joint=False):
    st = _original(X, S2, window=window, min_pairs=min_pairs, targets=targets, joint=joint)
    if _kind["now"] != "noise":
        st.tau2 = tau2(st, X, S2, targets, joint, _kind["now"])
    return st


G.pair_stats = pair_stats       # the gradient solvers look the function up here


def data(case, seed):
    if case == "real":
        truth = lear.load_example()[1]
        return lear.add_noise(truth, sigma=100, seed=100 + seed), truth
    if case == "spread":
        truth = lear.load_example()[1]
        return lear.add_noise(truth, sigma=100, sigma_spread=0.6, seed=3 + seed), truth
    kw = dict(n_traces=1200, n_loci=40, n_dims=1, sigma=80, sigma_spread=0.5, domains=[(5, 18), (22, 36)], seed=11 + seed)
    return lear.simulate(**kw) if case == "sim" else lear.simulate(compaction_spread=0.4, **kw)


def bootstrap_check(n_boot=2000, seed=0):
    """The closed 'sampling' form against an actual bootstrap over traces, for the pairs of one locus."""
    obs = lear.load_example()[0]
    X, S2 = obs.positions[:, :, 0], obs.sigma[:, :, 0] ** 2
    a = X.shape[1] // 2
    st = _original(X, S2, targets=np.array([a]))
    closed = tau2(st, X, S2, np.array([a]), False, "sampling")[0]
    rng = np.random.default_rng(seed)
    ratios = []
    for j in np.where(st.weight[0] > 0)[0]:
        ok = st.mask[:, 0, j]
        d, s2 = st.D[ok, 0, j], S2[ok, a]
        idx = rng.integers(0, d.size, (n_boot, d.size))
        mu = d[idx].var(1) - s2[idx].mean(1)
        ratios.append(mu.var() / closed[j])
    return float(np.mean(ratios)), float(np.min(ratios)), float(np.max(ratios))


if __name__ == "__main__":
    n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    r = bootstrap_check()
    print(f"bootstrap variance / closed 'sampling' form over the partners of one locus: mean {r[0]:.3f} (range {r[1]:.2f} to {r[2]:.2f})")
    keys = ("mae_reduction_pct", "contact_error", "variance_ratio")
    for case in ("real", "spread", "sim", "compact"):
        res = {k: [] for k in KINDS}
        t0 = time.time()
        for seed in range(n_seeds):
            obs, truth = data(case, seed)
            for k in KINDS:
                _kind["now"] = k
                e = lear.evaluate(lear.correct(obs, method="sign").corrected, truth, obs)
                res[k].append([e[x] for x in keys])
        _kind["now"] = "noise"
        A = {k: np.array(v) for k, v in res.items()}
        print(f"\n{case}: {n_seeds} seeds, {time.time() - t0:.0f} s")
        print(f"  {'tau':9s} error reduction %     contact-map error    distance spread / true")
        for k in KINDS:
            mu, sd = A[k].mean(0), A[k].std(0, ddof=1) if n_seeds > 1 else np.zeros(3)
            print(f"  {k:9s} {mu[0]:6.2f} +- {sd[0]:4.2f}       {mu[1]:.4f} +- {sd[1]:.4f}     {mu[2]:.3f} +- {sd[2]:.3f}")
        for k in KINDS[1:]:
            d = A[k] - A["noise"]
            se = d.std(0, ddof=1) / np.sqrt(n_seeds) if n_seeds > 1 else np.zeros(3)
            print(f"  {k} minus noise (paired): reduction {d[:, 0].mean():+.2f} +- {se[0]:.2f} points, "
                  f"contact {d[:, 1].mean():+.4f} +- {se[1]:.4f}")
