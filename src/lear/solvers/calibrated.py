"""Calibrated corrections: scale a given correction direction to the LEAR target.

Any correction method proposes, for each target locus :math:`a`, a correction
:math:`\\Delta_{n,a}` of every localization :math:`n`. LEAR's own criterion says
how large the corrections of one locus should be in total: after correcting,
the displacement variance to each partner :math:`j` should equal
:math:`\\mu_{aj}=\\operatorname{Var}(d_{aj})-\\overline{\\sigma^2_a}`, where
:math:`d_{aj}=x_a-x_j`. This module keeps the direction of a proposal and picks
one scale :math:`\\kappa_a\\ge 0` per locus that best meets that criterion:

.. math::

    \\kappa_a=\\arg\\min_{\\kappa}\\sum_{j}\\bigl(\\operatorname{Var}(d_{aj}+\\kappa\\Delta_a)-\\mu_{aj}\\bigr)^2,
    \\qquad
    \\operatorname{Var}(d+\\kappa\\Delta)=V_0+2\\kappa\\,\\operatorname{Cov}(d,\\Delta)+\\kappa^2\\operatorname{Var}(\\Delta),

with all moments taken over the traces where both loci are localized. The
objective is a quartic in one variable, so a fine grid finds the minimum exactly
enough at negligible cost; no iterative search over individual localizations is
needed.

When a locus's sampled noise variance exceeds the nominal :math:`\overline{\sigma^2_a}`,
the target cannot be met exactly near the ideal scale; the quartic then has two
near-minima on either side of it, and the grid returns the smaller (more
conservative) one.

Used with the (scale-mixture) GEB posterior mean as the proposal (method ``"gebc"``), this keeps
GEB's per-localization weighting (a precise localization is barely moved) while
undoing its known shrinkage of distances.
"""
from __future__ import annotations

import time

import numpy as np


def calibrate(X: np.ndarray, S2: np.ndarray, direction: np.ndarray, window: int = 25, min_pairs: int = 10,
              kappa_max: float = 2.0, grid_points: int = 401, weighted: bool = True,
              pair_covariance: bool = True, ridge: float = 0.05) -> tuple[np.ndarray, dict]:
    """Scale ``direction`` per locus so that corrected variances meet the LEAR target.

    X, S2, direction : (n_traces, n_loci); NaN in X marks missing localizations.
    Every partner within ``window`` gives one estimate of the right size; they are
    combined by least squares, each weighted by the inverse sampling variance of its
    target, :math:`1/\tau^2_{aj}\approx c_{aj}/(2V_{aj}^2)` for :math:`c_{aj}` shared traces
    (``weighted=False`` gives every pair equal weight). Because all pairs of locus
    :math:`a` contain the same localizations of :math:`a`, their estimates are
    correlated; with ``pair_covariance`` (default) they are combined by generalized
    least squares with the full covariance
    :math:`\Sigma_{jk}\approx 2\,\mathrm{Cov}(d_{aj},d_{ak})^2 c_{jk}/(c_jc_k)`, which counts a
    group of strongly correlated pairs as roughly one piece of evidence.
    Returns ``delta = kappa[a] * direction[:, a]`` (0 where missing) and info
    with the chosen ``kappa`` per locus.
    """
    t0 = time.time()
    n, L = X.shape
    ok = ~np.isnan(X)
    Xz = np.where(ok, X, 0.0)
    Dz = np.where(ok, np.nan_to_num(direction), 0.0)
    Sz = np.where(ok, S2, 0.0)
    grid = np.linspace(0.0, kappa_max, grid_points)
    kappa = np.zeros(L)
    for a in range(L):
        J = np.array([j for j in range(max(0, a - window), min(L, a + window + 1)) if j != a])
        if J.size == 0:
            continue
        m = (ok[:, [a]] & ok[:, J]).astype(float)          # (n, |J|) both localized
        c = m.sum(0)
        use = c > min_pairs
        if not use.any():
            continue
        m, c, J = m[:, use], c[use], J[use]
        d = (Xz[:, [a]] - Xz[:, J]) * m
        D = Dz[:, [a]] * m
        md, mD = d.sum(0) / c, D.sum(0) / c
        V0 = (d ** 2).sum(0) / c - md ** 2
        C1 = (d * D).sum(0) / c - md * mD
        V2 = (D ** 2).sum(0) / c - mD ** 2
        s2a = (Sz[:, [a]] * m).sum(0) / c
        # residual(kappa, j) = Var(d + kappa*D) - mu = s2a + 2 kappa C1 + kappa^2 V2
        r = s2a[None] + 2 * grid[:, None] * C1[None] + grid[:, None] ** 2 * V2[None]
        if pair_covariance:
            # the pair estimates share locus a (and partners overlap), so they are
            # correlated: Cov(Var u, Var v) ~ 2 Cov(u, v)^2 c_uv / (c_u c_v) for sample
            # variances over overlapping trace sets (Gaussian approximation)
            dc = (d - md[None]) * m
            cjk = m.T @ m
            cov = (dc.T @ dc) / np.maximum(cjk, 1)
            Sig = 2.0 * cov ** 2 * cjk / np.outer(c, c)
            Sig += ridge * np.mean(np.diag(Sig)) * np.eye(len(c))
            W = np.linalg.inv(Sig)
            obj = np.einsum("gj,jk,gk->g", r, W, r)
        else:
            wts = c / (2.0 * np.maximum(V0, 1e-12) ** 2) if weighted else np.ones_like(c)
            obj = (wts[None] * r ** 2).sum(1)
        kappa[a] = grid[np.argmin(obj)]
    delta = np.where(ok, kappa[None] * Dz, 0.0)
    return delta, {"kappa": np.round(kappa, 4).tolist(), "seconds": round(time.time() - t0, 3)}


def solve_gebc(X: np.ndarray, S2: np.ndarray, window: int = 25, min_pairs: int = 10, device=None,
               **calib_options) -> tuple[np.ndarray, dict]:
    """GEB posterior mean as the direction, LEAR criterion for the size (``method="gebc"``).

    The direction comes from the scale-mixture GEB (:func:`lear.solvers.bayes.solve_gebm`),
    which allows each cell its own compaction; ``mixture=False`` uses plain GEB.
    """
    from .bayes import solve_geb, solve_gebm

    t0 = time.time()
    mixture = calib_options.pop("mixture", True)
    P, ginfo = (solve_gebm if mixture else solve_geb)(X, S2, min_pairs=min_pairs, device=device)
    direction = np.where(np.isnan(X), 0.0, P - np.nan_to_num(X))
    delta, info = calibrate(X, S2, direction, window=window, min_pairs=min_pairs, **calib_options)
    info["seconds"] = round(time.time() - t0, 3)
    return delta, info
