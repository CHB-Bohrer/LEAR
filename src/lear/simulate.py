"""Simulated chromatin traces with known truth, for testing LEAR.

Two ingredients:

* **Structure.** A confined Gaussian chain: consecutive loci are joined by
  Gaussian bonds of size ``bond`` (nm per locus step and dimension), with a weak
  harmonic tether to the trace centre so that distant loci saturate the way real
  chromatin does. Optional domains (TAD-like blocks) add extra attraction
  inside blocks. Each trace is placed at a random offset in the field of view.
* **Measurement.** Each localization gets its own error standard deviation
  ``sigma[n, a]`` (drawn log-normally around ``sigma`` when ``sigma_spread > 0``,
  mimicking spots with different photon counts) and is detected with
  probability ``detection``.

The log-normal model: ``sigma_{n,a} = sigma * exp(s * g - s^2 / 2)`` with
``g ~ N(0,1)`` and ``s = sigma_spread``, so the mean error variance is kept
close to ``sigma^2`` while individual spots differ by factors of
``exp(+-2 s)``.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from .data import Traces


def chain_covariance(n_loci: int, bond: float = 60.0, tether: float = 0.02, domains: Optional[list] = None,
                     domain_strength: float = 2.0) -> np.ndarray:
    """Covariance (per dimension, nm^2) of a confined Gaussian chain.

    Precision matrix = graph Laplacian of the chain (bond springs 1/bond^2),
    + tether/bond^2 on the diagonal, + extra springs between all loci within
    each domain (``domains`` = list of (start, stop) index pairs).
    """
    k = 1.0 / bond ** 2
    Q = np.zeros((n_loci, n_loci))
    for i in range(n_loci - 1):
        Q[i, i] += k; Q[i + 1, i + 1] += k
        Q[i, i + 1] -= k; Q[i + 1, i] -= k
    for (a, b) in (domains or []):
        m = b - a
        kk = domain_strength * k / max(m, 1)
        for i in range(a, b):
            for j in range(i + 1, b):
                Q[i, i] += kk; Q[j, j] += kk; Q[i, j] -= kk; Q[j, i] -= kk
    Q += tether * k * np.eye(n_loci)
    return np.linalg.inv(Q)


def simulate(n_traces: int = 1000, n_loci: int = 40, n_dims: int = 3, bond: float = 60.0, tether: float = 0.02,
             domains: Optional[list] = None, sigma: float = 80.0, sigma_spread: float = 0.0,
             sigma_per_dim: Optional[tuple] = None, detection: float = 0.8, field: float = 50_000.0,
             compaction_spread: float = 0.0, seed: int = 0) -> tuple[Traces, Traces]:
    """Return ``(observed, truth)``; ``observed.sigma`` holds the true
    per-localization errors that were applied.

    ``sigma_per_dim`` scales sigma per dimension, e.g. ``(1, 1, 2)`` for a
    z error twice the lateral one. ``compaction_spread`` gives each trace its own
    overall size: the structure is multiplied by a log-normal factor with this
    log-s.d. (mean square 1), as real cells differ in how compact the fiber is
    (about 0.4 in the example data).
    """
    rng = np.random.default_rng(seed)
    C = chain_covariance(n_loci, bond, tether, domains)
    Lc = np.linalg.cholesky(C + 1e-9 * np.eye(n_loci))
    Y = np.einsum("ij,ndj->nid", Lc, rng.standard_normal((n_traces, n_dims, n_loci)))
    if compaction_spread:
        c = float(compaction_spread)
        Y *= np.exp(c * rng.standard_normal((n_traces, 1, 1)) - c * c)
    Y += rng.uniform(0, field, size=(n_traces, 1, n_dims))
    s = float(sigma_spread)
    g = rng.standard_normal((n_traces, n_loci, 1))
    sig = sigma * np.exp(s * g - s * s / 2) * np.ones((1, 1, n_dims))
    if sigma_per_dim is not None:
        sig = sig * np.asarray(sigma_per_dim, float)[None, None, :]
    obs = Y + sig * rng.standard_normal(Y.shape)
    miss = rng.random((n_traces, n_loci)) > detection
    obs[miss] = np.nan
    sig = sig.copy(); sig[miss] = np.nan
    truth_pos = Y.copy(); truth_pos[miss] = np.nan
    return Traces(obs, sig), Traces(truth_pos)


def add_noise(truth: Traces, sigma: float = 100.0, sigma_spread: float = 0.0, seed: int = 0) -> Traces:
    """Add (optionally uneven) Gaussian localization error to given true traces
    (e.g. the example's real structures). Returns observed traces with ``.sigma``."""
    rng = np.random.default_rng(seed)
    P = truth.positions
    s = float(sigma_spread)
    g = rng.standard_normal(P.shape[:2] + (1,))
    sig = sigma * np.exp(s * g - s * s / 2) * np.ones((1, 1, P.shape[2]))
    obs = P + sig * rng.standard_normal(P.shape)
    sig = np.where(np.isnan(P), np.nan, sig)
    return Traces(obs, sig, truth.trace_ids.copy(), truth.dims)
