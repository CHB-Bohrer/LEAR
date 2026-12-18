"""Where the per-localization uncertainty comes from.

LEAR needs the localization error of every localization. Three ways to get it:

1. **Measured per spot** by the fitting software (most fitters report a
   precision or CRLB per spot): pass it as an array to :func:`lear.correct`.
2. **From photon counts** with :func:`sigma_from_photons` (Mortensen et al.
   2010), when the fitter reports photons and background but not a precision.
3. **Estimated from the data** with :func:`estimate_sigma`: half the variance
   of locus-to-locus displacements (the *variogram*) grows with genomic
   separation from a floor set by the localization error (a *nugget* in
   geostatistics); extrapolating to zero separation estimates the error. :func:`sigma_upper_bound` gives the
   user guide's worst-case value from neighbouring loci.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from .data import Traces


def sigma_from_photons(photons, background=0.0, psf_sigma: float = 130.0, pixel: float = 100.0,
                       estimator: str = "mle") -> np.ndarray:
    """Localization precision (nm, per coordinate) of a 2-D Gaussian spot fit.

    Parameters
    ----------
    photons : detected signal photons per spot (array).
    background : background photons per pixel (array or scalar).
    psf_sigma : standard deviation of the PSF (nm).
    pixel : camera pixel size in the sample (nm).
    estimator : "mle" (maximum-likelihood fit) or "lsq" (least squares).

    Mortensen, Churchman, Spudich & Flyvbjerg, Nat. Methods 7, 377 (2010):
    with s_a^2 = s^2 + a^2/12 and tau = 2 pi s_a^2 b / (N a^2),
    LSQ: var = s_a^2/N (16/9 + 4 tau); MLE: var = s_a^2/N (1 + 4 tau + sqrt(2 tau / (1 + 4 tau))).
    """
    N = np.asarray(photons, float)
    b = np.asarray(background, float)
    sa2 = psf_sigma ** 2 + pixel ** 2 / 12.0
    tau = 2 * np.pi * sa2 * b / (N * pixel ** 2)
    if estimator == "lsq":
        var = sa2 / N * (16.0 / 9.0 + 4 * tau)
    elif estimator == "mle":
        var = sa2 / N * (1 + 4 * tau + np.sqrt(2 * tau / (1 + 4 * tau)))
    else:
        raise ValueError("estimator must be 'mle' or 'lsq'")
    return np.sqrt(var)


def variogram(traces: Traces, max_sep: Optional[int] = None) -> np.ndarray:
    """gamma[s, d] = half the mean variance of displacements between loci s apart
    (s = 0..max_sep), per dimension, averaged over all locus pairs at that separation."""
    X = traces.positions
    n, L, nd = X.shape
    max_sep = max_sep or L - 1
    g = np.full((max_sep + 1, nd), np.nan)
    g[0] = 0.0
    for s in range(1, max_sep + 1):
        d = X[:, s:, :] - X[:, :-s, :]
        with np.errstate(invalid="ignore"):
            v = np.nanvar(d, axis=0)        # (L - s, nd)
            cnt = (~np.isnan(d)).sum(0)
        v = np.where(cnt > 10, v, np.nan)
        g[s] = 0.5 * np.nanmean(v, axis=0)
    return g


def sigma_upper_bound(traces: Traces) -> np.ndarray:
    """Worst-case error per dimension from neighbouring loci (user guide).

    Half the displacement variance of adjacent loci is sigma^2 plus the true
    structure's contribution, so its square root over-estimates sigma.
    """
    return np.sqrt(variogram(traces, 1)[1])


def estimate_sigma(traces: Traces, n_boot: int = 0, seed: int = 0, return_ci: bool = False):
    """Estimate the localization error per dimension from the data alone.

    Uses the two nearest separations of the variogram,
    ``sigma^2 = 2 gamma(1) - gamma(2)``: a straight line through gamma(1) and
    gamma(2) extrapolated to zero separation. If the true structure's variogram
    is locally linear (a Gaussian chain at short range) this is exact; real
    chromatin variograms bend downward, which makes the estimate err on the
    high side (the user guide's advice: when unsure, overestimate a little;
    LEAR still helps with sigma 30 % too high). It needs dense loci (neighbours
    closer than about the size of the error); otherwise prefer a measured sigma.

    ``n_boot`` > 0 resamples traces to give a confidence interval
    (``return_ci=True`` returns ``(sigma, low, high)`` with 2.5/97.5 percentiles).
    """
    def one(t):
        g = variogram(t, 2)
        return np.sqrt(np.clip(2 * g[1] - g[2], 0, None))

    est = one(traces)
    if not return_ci:
        return est
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(max(n_boot, 1)):
        idx = rng.integers(0, traces.n_traces, traces.n_traces)
        boots.append(one(traces.subset(traces=idx)))
    boots = np.array(boots)
    return est, np.percentile(boots, 2.5, axis=0), np.percentile(boots, 97.5, axis=0)
