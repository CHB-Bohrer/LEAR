"""Gaussian empirical Bayes (GEB) correction: a closed-form alternative.

Treat each trace's true positions (one dimension) as a draw from a multivariate
normal over loci, plus an unknown offset of the whole trace in the field of
view, observed with independent errors of known size:

.. math::  x_n = c_n\\mathbf 1 + y_n + e_n,\\qquad y_n\\sim N(\\mu, C),\\qquad e_n\\sim N(0, S_n),

with :math:`S_n=\\operatorname{diag}(\\sigma^2_{n,1},\\dots)` holding the
per-localization error variances. The structure covariance :math:`C` is
estimated from the data themselves (hence *empirical* Bayes): half the variance
of each locus-to-locus displacement, minus the mean error variances, is the
variogram :math:`\\gamma_{ij}`; double-centering it,
:math:`C = -P\\gamma P` with :math:`P = I-\\mathbf 1\\mathbf 1^\\top/L`, gives the
covariance of the trace-centered structure (the same step as classical
multidimensional scaling). The offset gets a flat prior.

The posterior mean of the true positions is then

.. math::  \\hat y_n = \\mu + C_{\\cdot o}(C_{oo}+S_{n,oo})^{-1}(x_{n,o}-\\mu_o-\\bar c_n),

where :math:`o` are the loci localized in trace :math:`n`. It weighs each
localization by its own error: a precise localization is barely moved, an
uncertain one is pulled toward what its neighbours predict. The same formula
predicts missing loci (``impute=True``), and the posterior variance gives a new
per-localization uncertainty after correction.

This estimator minimizes the mean squared error if the model holds, but like
any posterior mean it shrinks: corrected distances vary *less* than true ones.
The variance-matching LEAR objective does not have that bias, which matters for
contact frequencies; see the benchmark in the design document.
"""
from __future__ import annotations

import time
from typing import Optional

import numpy as np


def _fill_by_separation(G: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Fill invalid entries of a locus-by-locus matrix with the median of valid
    entries at the same genomic separation (or the nearest separation that has one)."""
    L = G.shape[0]
    out = G.copy()
    sep = np.abs(np.arange(L)[:, None] - np.arange(L)[None, :])
    med = np.full(L, np.nan)
    for s in range(L):
        v = G[(sep == s) & valid]
        if v.size:
            med[s] = np.median(v)
    good = np.where(~np.isnan(med))[0]
    if good.size == 0:
        raise ValueError("no locus pairs with enough traces to estimate the structure")
    for s in range(L):
        if np.isnan(med[s]):
            med[s] = med[good[np.argmin(np.abs(good - s))]]
    out[~valid] = med[sep[~valid]]
    return out


def structure_model(X: np.ndarray, S2: np.ndarray, min_pairs: int = 10):
    """Estimate the mean ``mu`` (gauge: zero mean over loci) and the centered
    structure covariance ``C`` of one dimension. Loci must all have data."""
    n, L = X.shape
    ok = ~np.isnan(X)
    Xz = np.where(ok, X, 0.0)
    S2z = np.where(ok, S2, 0.0)
    okf = ok.astype(float)
    cnt = okf.T @ okf
    valid = cnt > min_pairs
    np.fill_diagonal(valid, True)
    c = np.maximum(cnt, 1)
    # pairwise-complete moments of d_ij = x_i - x_j, via sums over traces
    sx = (Xz.T @ okf)            # sum over traces where both seen of x_i  [i, j]
    sxx = ((Xz ** 2).T @ okf)
    sxy = Xz.T @ Xz
    mean_d = (sx - sx.T) / c
    e_d2 = (sxx + sxx.T - 2 * sxy) / c
    var_d = e_d2 - mean_d ** 2
    s2 = (S2z.T @ okf) / c        # mean error variance of i over traces where both seen
    gamma = 0.5 * (var_d - s2 - s2.T)
    np.fill_diagonal(gamma, 0.0)
    gamma = _fill_by_separation(gamma, valid)
    gamma = 0.5 * (gamma + gamma.T)
    # mean positions from the mean displacements (least squares, gauge sum(mu)=0)
    iu = np.triu_indices(L, 1)
    use = valid[iu]
    A = np.zeros((int(use.sum()) + 1, L))
    r = np.arange(int(use.sum()))
    A[r, iu[0][use]] = 1.0
    A[r, iu[1][use]] = -1.0
    A[-1, :] = 1.0
    b = np.concatenate([mean_d[iu][use], [0.0]])
    mu = np.linalg.lstsq(A, b, rcond=None)[0]
    P = np.eye(L) - 1.0 / L
    C = -P @ gamma @ P
    w, V = np.linalg.eigh(C)
    floor = max(w.max(), 1e-12) * 1e-6
    C = (V * np.clip(w, floor, None)) @ V.T
    return mu, C


def solve_geb(X: np.ndarray, S2: np.ndarray, min_pairs: int = 10, impute: bool = False,
              device: Optional[str] = None, batch: int = 4096) -> tuple[np.ndarray, dict]:
    """Posterior-mean correction of one dimension.

    Returns ``corrected`` (n_traces, n_loci) positions (NaN where missing unless
    ``impute``) and info with ``posterior_sigma`` (same shape), ``mu`` and ``C``.
    ``device`` = None uses NumPy; "cuda"/"cpu"/"auto" uses PyTorch batched solves.
    """
    t0 = time.time()
    n, L = X.shape
    ok = ~np.isnan(X)
    mu, C = structure_model(X, S2, min_pairs=min_pairs)
    kappa = 1e4 * float(np.mean(np.diag(C)))      # effectively flat prior on the residual offset
    Cf = C + kappa
    M = ok.astype(float)
    off = np.where(ok, X - mu, 0.0).sum(1) / np.maximum(M.sum(1), 1)
    R = np.where(ok, X - mu - off[:, None], 0.0)
    S = np.where(ok, S2, 1.0)
    out = np.empty((n, L))
    post = np.empty((n, L))
    if device is None:
        for s in range(0, n, batch):
            sl = slice(s, s + batch)
            Mb = M[sl]
            A = Mb[:, :, None] * Cf[None] * Mb[:, None, :] + np.einsum("ni,ij->nij", S[sl], np.eye(L))
            w = np.linalg.solve(A, R[sl][:, :, None])[:, :, 0]
            out[sl] = mu + off[sl, None] + np.einsum("ij,nj->ni", Cf, Mb * w)
            K = Cf[None] * Mb[:, None, :]                       # C_{. o}
            Ainv_Kt = np.linalg.solve(A, np.transpose(K, (0, 2, 1)))
            post[sl] = np.diag(Cf)[None] - np.einsum("nij,nji->ni", K, Ainv_Kt)
    else:
        import torch
        from ..backend import resolve_device
        dev = resolve_device(device)
        f64 = torch.float64 if dev.type != "mps" else torch.float32
        Ct = torch.as_tensor(Cf, dtype=f64, device=dev)
        I = torch.eye(L, dtype=f64, device=dev)
        for s in range(0, n, batch):
            sl = slice(s, s + batch)
            Mb = torch.as_tensor(M[sl], dtype=f64, device=dev)
            Sb = torch.as_tensor(S[sl], dtype=f64, device=dev)
            Rb = torch.as_tensor(R[sl], dtype=f64, device=dev)
            A = Mb[:, :, None] * Ct[None] * Mb[:, None, :] + Sb[:, :, None] * I[None]
            w = torch.linalg.solve(A, Rb[:, :, None])[:, :, 0]
            corr = (Mb * w) @ Ct.T
            K = Ct[None] * Mb[:, None, :]
            AK = torch.linalg.solve(A, K.transpose(1, 2))
            pv = torch.diagonal(Ct)[None] - torch.einsum("nij,nji->ni", K, AK)
            out[sl] = mu + off[sl, None] + corr.cpu().numpy()
            post[sl] = pv.cpu().numpy()
    post = np.sqrt(np.clip(post, 0, None))     # posterior sd of each corrected coordinate
    if not impute:
        out[~ok] = np.nan
        post[~ok] = np.nan
    return out, {"posterior_sigma": post, "mu": mu, "C": C, "kappa": kappa,
                 "seconds": time.time() - t0}


def _gauss_posterior(Cf, M, S, R, device=None, batch: int = 4096):
    """For each trace: posterior mean and variance of the structure under prior
    covariance ``Cf`` and the marginal log-likelihood of its residuals ``R``."""
    n, L = M.shape
    mean = np.empty((n, L)); var = np.empty((n, L)); ll = np.empty(n)
    if device is None:
        for s in range(0, n, batch):
            sl = slice(s, s + batch)
            Mb = M[sl]
            A = Mb[:, :, None] * Cf[None] * Mb[:, None, :] + np.einsum("ni,ij->nij", S[sl], np.eye(L))
            Lc = np.linalg.cholesky(A)
            z = np.linalg.solve(Lc, R[sl][:, :, None])[:, :, 0]
            ll[sl] = -0.5 * (z ** 2).sum(1) - np.log(np.diagonal(Lc, axis1=1, axis2=2)).sum(1)
            w = np.linalg.solve(A, R[sl][:, :, None])[:, :, 0]
            mean[sl] = (Mb * w) @ Cf.T
            K = Cf[None] * Mb[:, None, :]
            var[sl] = np.diag(Cf)[None] - np.einsum("nij,nji->ni", K, np.linalg.solve(A, np.transpose(K, (0, 2, 1))))
        return mean, var, ll
    import torch
    from ..backend import resolve_device
    dev = resolve_device(device)
    f = torch.float64 if dev.type != "mps" else torch.float32
    Ct = torch.as_tensor(Cf, dtype=f, device=dev)
    I = torch.eye(L, dtype=f, device=dev)
    for s in range(0, n, batch):
        sl = slice(s, s + batch)
        Mb = torch.as_tensor(M[sl], dtype=f, device=dev)
        Rb = torch.as_tensor(R[sl], dtype=f, device=dev)
        A = Mb[:, :, None] * Ct[None] * Mb[:, None, :] + torch.as_tensor(S[sl], dtype=f, device=dev)[:, :, None] * I[None]
        Lc = torch.linalg.cholesky(A)
        z = torch.linalg.solve_triangular(Lc, Rb[:, :, None], upper=False)[:, :, 0]
        ll[sl] = (-0.5 * (z ** 2).sum(1) - torch.log(torch.diagonal(Lc, dim1=1, dim2=2)).sum(1)).cpu().numpy()
        w = torch.cholesky_solve(Rb[:, :, None], Lc)[:, :, 0]
        mean[sl] = ((Mb * w) @ Ct.T).cpu().numpy()
        K = Ct[None] * Mb[:, None, :]
        AK = torch.cholesky_solve(K.transpose(1, 2), Lc)
        var[sl] = (torch.diagonal(Ct)[None] - torch.einsum("nij,nji->ni", K, AK)).cpu().numpy()
    return mean, var, ll


def solve_gebm(X: np.ndarray, S2: np.ndarray, min_pairs: int = 10, impute: bool = False,
               device: Optional[str] = None, scales: Optional[np.ndarray] = None,
               em_iters: int = 200) -> tuple[np.ndarray, dict]:
    """GEB with a per-trace compaction scale (scale mixture), fitted by EM.

    Real chromatin traces differ in how compact the whole fiber is in each cell:
    the structure of trace :math:`n` is :math:`s_n y_n` with :math:`y_n\\sim N(0, C)`
    and a scale :math:`s_n` that varies between cells. The scales are not known,
    so they get a discrete prior on a geometric grid :math:`s_1..s_K` with weights
    :math:`\\pi_k` estimated from the data by expectation-maximization:

    .. math::  r_{nk}\\propto\\pi_k\\,N(x_{n,o};\\,\\mu,\\ s_k^2C_{oo}+S_{n,oo}),\\qquad \\pi_k=\\tfrac1n\\textstyle\\sum_n r_{nk}.

    The posterior mean is the responsibility-weighted average of the K
    Gaussian posterior means, and the posterior variance includes the spread
    between them. Returns the same as :func:`solve_geb`, plus ``scale_weights``.
    """
    t0 = time.time()
    n, L = X.shape
    ok = ~np.isnan(X)
    mu, C = structure_model(X, S2, min_pairs=min_pairs)
    scales = np.geomspace(0.3, 3.0, 17) if scales is None else np.asarray(scales, float)
    kappa = 1e2 * float(np.mean(np.diag(C)))     # broad prior on the residual offset
    M = ok.astype(float)
    off = np.where(ok, X - mu, 0.0).sum(1) / np.maximum(M.sum(1), 1)
    R = np.where(ok, X - mu - off[:, None], 0.0)
    S = np.where(ok, S2, 1.0)
    K = len(scales)
    means = np.empty((K, n, L)); vars_ = np.empty((K, n, L)); ll = np.empty((n, K))
    for k, s in enumerate(scales):
        means[k], vars_[k], ll[:, k] = _gauss_posterior(s * s * C + kappa, M, S, R, device)
    pi = np.full(K, 1.0 / K)
    for _ in range(em_iters):
        lr = ll + np.log(pi + 1e-300)
        lr -= lr.max(1, keepdims=True)
        r = np.exp(lr)
        r /= r.sum(1, keepdims=True)
        pi_new = r.mean(0)
        if np.max(np.abs(pi_new - pi)) < 1e-7:
            pi = pi_new
            break
        pi = pi_new
    pm = np.einsum("nk,kni->ni", r, means)
    pv = np.einsum("nk,kni->ni", r, vars_ + means ** 2) - pm ** 2
    out = mu + off[:, None] + pm
    post = np.sqrt(np.clip(pv, 0, None))
    if not impute:
        out[~ok] = np.nan
        post[~ok] = np.nan
    trace_scale = r @ scales
    return out, {"posterior_sigma": post, "mu": mu, "C": C, "scale_weights": np.round(pi, 4).tolist(),
                 "scales": scales.tolist(), "trace_scale": trace_scale, "seconds": time.time() - t0}
