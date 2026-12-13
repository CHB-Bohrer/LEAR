"""How good is a correction? Metrics that need the ground truth (simulations)
and summaries that do not (real data)."""
from __future__ import annotations

from typing import Optional

import numpy as np

from .data import Traces


def _arr(t):
    return t.positions if isinstance(t, Traces) else np.asarray(t, float)


def localization_error(est, truth) -> dict:
    """Mean absolute and RMS error per coordinate (nm), over localized entries."""
    e = _arr(est) - _arr(truth)
    return {"mae": float(np.nanmean(np.abs(e))), "rmse": float(np.sqrt(np.nanmean(e ** 2))),
            "median": float(np.nanmedian(np.abs(e)))}


def distances(t, metric: str = "euclidean") -> np.ndarray:
    """(n_traces, n_loci, n_loci) locus-to-locus distances (nm).
    With one dimension this is |x_i - x_j| (the user guide's convention)."""
    X = _arr(t)
    if X.ndim == 2:
        X = X[:, :, None]
    d = X[:, :, None, :] - X[:, None, :, :]
    return np.sqrt((d ** 2).sum(-1)) if metric == "euclidean" else np.abs(d).sum(-1)


def contact_frequency(t, threshold: float = 150.0) -> np.ndarray:
    """Fraction of traces with the two loci closer than ``threshold`` (nm)."""
    D = distances(t)
    ok = ~np.isnan(D)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(ok, D < threshold, False).sum(0) / ok.sum(0)


def contact_error(est, truth, threshold: float = 150.0) -> float:
    """Mean absolute difference between estimated and true contact maps."""
    a, b = contact_frequency(est, threshold), contact_frequency(truth, threshold)
    iu = np.triu_indices(a.shape[0], 1)
    return float(np.nanmean(np.abs(a[iu] - b[iu])))


def distance_variance_ratio(est, truth) -> float:
    """Median over locus pairs of Var(estimated displacement)/Var(true).
    1 = distances spread like the truth; >1 = inflated by error; <1 = shrunk."""
    X, T = _arr(est), _arr(truth)
    if X.ndim == 2:
        X, T = X[:, :, None], T[:, :, None]
    L = X.shape[1]
    iu = np.triu_indices(L, 1)
    with np.errstate(invalid="ignore"):
        dx = X[:, :, None, :] - X[:, None, :, :]
        dt = T[:, :, None, :] - T[:, None, :, :]
        r = np.nanvar(dx, 0).sum(-1)[iu] / np.nanvar(dt, 0).sum(-1)[iu]
    return float(np.nanmedian(r))


def distance_error(est, truth) -> float:
    """Mean absolute error of the locus-to-locus distances (nm)."""
    a, b = distances(est), distances(truth)
    L = a.shape[1]
    iu = np.triu_indices(L, 1)
    return float(np.nanmean(np.abs(a[:, iu[0], iu[1]] - b[:, iu[0], iu[1]])))


def evaluate(est, truth, observed=None, threshold: float = 150.0) -> dict:
    """All ground-truth metrics in one dict; with ``observed`` also the
    percentage reduction of the mean absolute error."""
    out = localization_error(est, truth)
    out["distance_mae"] = distance_error(est, truth)
    out["contact_error"] = contact_error(est, truth, threshold)
    out["variance_ratio"] = distance_variance_ratio(est, truth)
    if observed is not None:
        raw = localization_error(observed, truth)["mae"]
        out["mae_reduction_pct"] = 100 * (1 - out["mae"] / raw)
    return out
