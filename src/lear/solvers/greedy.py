"""The original LEAR search, vectorized.

The 2023 script corrects one target locus at a time by a greedy random search:
pick a random trace, nudge its correction by plus or minus ``sigma/40``, keep the
move if the log-likelihood of the distance variances improves, and stop after
``10 * n_traces`` failed tries in a row. This module runs the same search for
every target locus *simultaneously* (one random move per target per iteration)
and updates the variance sums incrementally, so each move costs O(n_loci)
instead of O(n_traces * n_loci). The result is statistically the same algorithm
as the script, in seconds instead of hours.

With per-localization uncertainties the step for trace ``n`` is
``sigma_{n,a} / step_divisor`` so noisier localizations move in larger steps.
"""
from __future__ import annotations

import time

import numpy as np

from ..moments import PairStats


def solve_greedy(st: PairStats, sigma_target: np.ndarray, step_divisor: float = 40.0,
                 patience: float = 10.0, max_iter: int = 5_000_000, seed: int = 0,
                 verbose: bool = False) -> tuple[np.ndarray, dict]:
    """Greedy random-search corrections for every target locus.

    Parameters
    ----------
    st : pair statistics from :func:`lear.moments.pair_stats` (targets = rows).
    sigma_target : (n_traces, n_targets) localization error of each target
        localization (NaN where missing).
    step_divisor : step size is ``sigma / step_divisor`` (original: 40).
    patience : stop a target after ``patience * n_traces`` failed moves in a row
        (original: 10).

    Returns ``delta`` (n_traces, n_targets) and an info dict.
    """
    rng = np.random.default_rng(seed)
    n, T, L = st.D.shape
    m = st.mask
    c = np.maximum(st.count, 1).astype(float)
    W = st.weight
    inv2t = W / (2 * st.tau2)
    S1 = st.D.sum(0)
    S2 = (st.D ** 2).sum(0)
    v = S2 / c - (S1 / c) ** 2
    ll = -((v - st.mu) ** 2 * inv2t).sum(1)
    step = np.nan_to_num(np.asarray(sigma_target, float) / step_divisor)
    has_pairs = W.sum(1) > 0
    active = has_pairs.copy()
    tries = np.zeros(T, int)
    delta = np.zeros((n, T))
    limit = int(patience * n)
    ar = np.arange(T)
    it = acc = 0
    t0 = time.time()
    while active.any() and it < max_iter:
        it += 1
        pick = rng.integers(0, n, size=T)
        h = np.where(rng.random(T) < 0.5, 1.0, -1.0) * step[pick, ar]
        mm = m[pick, ar, :]
        d = st.D[pick, ar, :] + delta[pick, ar][:, None]
        hh = h[:, None]
        S1n = S1 + mm * hh
        S2n = S2 + mm * (2 * d * hh + hh ** 2)
        vn = S2n / c - (S1n / c) ** 2
        lln = -((vn - st.mu) ** 2 * inv2t).sum(1)
        ok = active & (lln > ll) & (h != 0)
        if ok.any():
            acc += int(ok.sum())
            S1[ok] = S1n[ok]
            S2[ok] = S2n[ok]
            ll[ok] = lln[ok]
            delta[pick[ok], ar[ok]] += h[ok]
        tries = np.where(ok, 0, tries + 1)
        active &= tries <= limit
        if verbose and it % 20000 == 0:
            print(f"  greedy iter {it}: {active.sum()} targets still searching, {acc} moves kept")
    delta[~np.isfinite(np.asarray(sigma_target, float))] = 0.0
    return delta, {"iterations": it, "accepted": acc, "seconds": time.time() - t0,
                   "loglik": ll.copy(), "converged": not active.any()}
