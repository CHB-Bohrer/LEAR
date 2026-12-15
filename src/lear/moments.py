"""The statistics LEAR fits: variances of locus-to-locus distances.

For one spatial dimension let :math:`x_{n,a}` be the measured position of locus
:math:`a` in trace :math:`n`, with localization error of standard deviation
:math:`\\sigma_{n,a}` (one value per localization). For a *target* locus
:math:`a` and a *partner* :math:`j` define the measured displacement
:math:`d_{n,aj} = x_{n,a} - x_{n,j}`. Across traces, with errors independent of
the structure,

.. math::  \\operatorname{Var}_n[d_{aj}] = V^{\\rm true}_{aj} + \\overline{\\sigma^2_a} + \\overline{\\sigma^2_j},

where the bars are averages over the traces in which both loci were seen. If
the error of the target locus were removed, the variance would drop to
:math:`\\mu_{aj} = \\operatorname{Var}_n[d_{aj}] - \\overline{\\sigma^2_a}`. LEAR
looks for per-trace corrections :math:`\\delta_{n,a}` that bring the variance of
:math:`d_{aj} + \\delta_a` to :math:`\\mu_{aj}` for every nearby partner at once.

The uncertainty of the target :math:`\\mu_{aj}` comes from the target locus's
noise. With :math:`c` traces, :math:`\\bar d` the mean displacement and
:math:`\\sigma_n` the target's per-localization error,

.. math::  \\tau^2_{aj} = \\frac{4\\sum_n (d_{n}-\\bar d)^2\\sigma_n^2 + 2\\sum_n\\sigma_n^4}{c^2},

the variance of :math:`\\operatorname{Var}[d+e]-\\overline{\\sigma^2}` for
:math:`e_n\\sim N(0,\\sigma_n^2)`. With a single :math:`\\sigma` this is the
quantity the original script estimated by drawing 500 noise samples.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np


@dataclass
class PairStats:
    """Everything the variance-matching objective needs for one dimension.

    Shapes: ``D``/``mask`` are (n_traces, n_loci, n_loci) with ``[n, a, j]`` the
    displacement target-minus-partner; the rest are (n_loci, n_loci).
    """

    D: np.ndarray        # displacement x_a - x_j (0 where masked)
    mask: np.ndarray     # both localized and pair used
    count: np.ndarray    # number of traces per pair
    weight: np.ndarray   # 1 for pairs included in the objective, else 0
    mu: np.ndarray       # target variance after removing the target's error
    tau2: np.ndarray     # variance of that target
    var_obs: np.ndarray  # observed variance
    s2_target: np.ndarray  # mean error variance of the target over the pair's traces
    s2_partner: np.ndarray


def pair_stats(X: np.ndarray, S2: np.ndarray, window: int = 25, min_pairs: int = 10,
               targets=None, joint: bool = False) -> PairStats:
    """Compute the variance targets for all (target, partner) pairs.

    Parameters
    ----------
    X : (n_traces, n_loci) positions in one dimension, NaN = missing.
    S2 : (n_traces, n_loci) per-localization error variances sigma^2.
    window : partners are loci with ``0 < |a - j| <= window`` (the original
        script's ``loci_to_include``). Distant loci vary so much that they carry
        almost no information about the error.
    min_pairs : a pair needs more than this many traces with both loci.
    targets : optional subset of target loci (rows) to compute.
    joint : if True, the target variance removes the error of *both* loci,
        ``mu = Var - s2_a - s2_j`` (for the joint solver that corrects all loci
        together); otherwise only the target's error is removed (original LEAR).
    """
    X = np.asarray(X, float)
    S2 = np.asarray(S2, float)
    n, L = X.shape
    ok = ~np.isnan(X)
    rows = np.arange(L) if targets is None else np.asarray(targets)
    Xz = np.where(ok, X, 0.0)
    S2z = np.where(ok, S2, 0.0)
    m = ok[:, rows, None] & ok[:, None, :]
    idx = np.arange(L)
    sep = np.abs(rows[:, None] - idx[None, :])
    W = (sep > 0) & (sep <= window)
    cnt = m.sum(0)
    W &= cnt > min_pairs
    m &= W[None]
    cnt = m.sum(0)
    c = np.maximum(cnt, 1)
    D = np.where(m, Xz[:, rows, None] - Xz[:, None, :], 0.0)
    mean = D.sum(0) / c
    dev = np.where(m, D - mean, 0.0)
    var = (dev ** 2).sum(0) / c
    s2a_n = np.where(m, S2z[:, rows, None], 0.0)
    s2j_n = np.where(m, S2z[:, None, :], 0.0)
    s2a = s2a_n.sum(0) / c
    s2j = s2j_n.sum(0) / c
    if joint:
        mu = var - s2a - s2j
        s2n = s2a_n + s2j_n
    else:
        mu = var - s2a
        s2n = s2a_n
    tau2 = (4 * (dev ** 2 * s2n).sum(0) + 2 * (s2n ** 2).sum(0)) / c ** 2
    tau2 = np.maximum(tau2, 1e-12)
    return PairStats(D=D, mask=m, count=cnt, weight=W.astype(float), mu=mu, tau2=tau2,
                     var_obs=var, s2_target=s2a, s2_partner=s2j)


def sigma_too_large(st: PairStats, dim_name: str = "x", warn: bool = True) -> float:
    """Fraction of used pairs whose implied true variance is negative.

    ``Var - s2_a - s2_j < 0`` cannot happen if sigma is right, so it means the
    sigma given is too large for those loci (the original script printed the
    same warning).
    """
    W = st.weight > 0
    if not W.any():
        return 0.0
    bad = (st.var_obs - st.s2_target - st.s2_partner)[W] < 0
    frac = float(bad.mean())
    if warn and frac > 0.05:
        warnings.warn(f"[{dim_name}] {100*frac:.1f}% of locus pairs vary less than the stated localization "
                      "error allows: sigma is probably too large.", stacklevel=3)
    return frac


def loglik(st: PairStats, delta: np.ndarray) -> np.ndarray:
    """Per-target log-likelihood (up to a constant) of corrections ``delta``.

    ``delta`` has shape (n_traces, n_targets). Returns (n_targets,).
    """
    Dd = np.where(st.mask, st.D + delta[:, :, None], 0.0)
    c = np.maximum(st.count, 1)
    mean = Dd.sum(0) / c
    v = (np.where(st.mask, Dd - mean, 0.0) ** 2).sum(0) / c
    return -(st.weight * (v - st.mu) ** 2 / (2 * st.tau2)).sum(1)


def pair_precision(st: PairStats, S2: np.ndarray, rows: np.ndarray, ridge: float = 0.05) -> np.ndarray:
    """Inverse covariance of the pair targets of each target locus.

    All pairs of target :math:`a` contain the same localization errors
    :math:`e_{n,a}`, so their targets are correlated. Extending the variance
    :math:`\\tau^2_{aj}` to a covariance over the traces where :math:`a`, :math:`j` and
    :math:`k` are all localized,

    .. math::  \\Sigma^{(a)}_{jk} = \\frac{4\\sum_n \\tilde d_{n,aj}\\tilde d_{n,ak}\\sigma^2_{n,a} + 2\\sum_n\\sigma^4_{n,a}}{c_{aj}\\,c_{ak}},

    with :math:`\\tilde d` the centered displacements; the diagonal is
    :math:`\\tau^2_{aj}`. A ridge (``ridge`` times the mean diagonal) keeps the
    inverse stable. Returns (n_targets, n_loci, n_loci), zero outside valid pairs.
    """
    n, R, L = st.D.shape
    m = st.mask.astype(float)
    c = np.maximum(st.count, 1).astype(float)
    mean = st.D.sum(0) / c
    dev = (st.D - mean[None]) * m
    S2z = np.where(np.isnan(S2), 0.0, S2)
    out = np.zeros((R, L, L))
    for i, a in enumerate(rows):
        v = np.where(st.weight[i] > 0)[0]
        if v.size == 0:
            continue
        s2 = S2z[:, a][:, None]
        dv, mv = dev[:, i, v], m[:, i, v]
        G = 4 * (dv * s2).T @ dv + 2 * (mv * s2 ** 2).T @ mv
        Sig = G / np.outer(c[i, v], c[i, v])
        Sig += ridge * np.mean(np.diag(Sig)) * np.eye(v.size)
        out[i][np.ix_(v, v)] = np.linalg.inv(Sig)
    return out
